#requires -Version 7.0
<#
MRI 分类项目演示脚本：默认只演示 5/8 对比、6/8 质量门、7/8 训练 1 轮。

用法：
  scripts\demo.cmd                       # 双击：5/8 + 6/8 + 7/8，每段前暂停
  pwsh -File scripts/demo.ps1 -All       # 完整 8 段演示（-Full 同义）
  pwsh -File scripts/demo.ps1 -Compact   # 同默认：5/8 + 6/8 + 7/8
  pwsh -File scripts/demo.ps1 -Only 5,6,7  # 自定义段号（0-8）
  pwsh -File scripts/demo.ps1 -Auto      # 不暂停，自动跑完（自测）
  pwsh -File scripts/demo.ps1 -SkipTrain # 跳过训练段

脚本不会重训三个模型、不会改写 git 历史；默认流程只读现有模型与报告，
并额外现场训练 1 轮 small_cnn。
#>
[CmdletBinding()]
param(
    [int[]]$Only,
    [switch]$All,
    [switch]$Compact,
    [switch]$Full,
    [switch]$Auto,
    [switch]$SkipTrain,
    [string]$Device = "cpu"
)

$ErrorActionPreference = "Continue"
$env:PYTHONUTF8 = "1"
try {
    [Console]::OutputEncoding = [System.Text.Encoding]::UTF8
    $OutputEncoding = [System.Text.Encoding]::UTF8
} catch {
    # 某些宿主不允许改编码，忽略
}

$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root
try {
    $Host.UI.RawUI.WindowTitle = "阿尔茨海默病 MRI 分类 · 项目演示"
} catch {
    # 非交互式宿主没有 RawUI
}

if (-not (Test-Path (Join-Path $Root "pyproject.toml"))) {
    Write-Host "找不到 pyproject.toml，请把本脚本放在项目的 scripts/ 目录下。" -ForegroundColor Red
    Read-Host "按 Enter 退出"
    exit 1
}

$PythonExe = "py"
$PythonPrefix = @("-3.13")
& $PythonExe @PythonPrefix --version *> $null
if ($LASTEXITCODE -ne 0) {
    $PythonExe = "python"
    $PythonPrefix = @()
}

$StepTitles = @{
    0 = "环境确认"
    1 = "版本与帮助"
    2 = "注册表 catalog"
    3 = "数据准备 prepare"
    4 = "推理 predict"
    5 = "对比 compare"
    6 = "质量门"
    7 = "训练 1 轮"
    8 = "追溯 run.yaml / 快照"
}

if ($All -or $Full) {
    $Selected = @(0, 1, 2, 3, 4, 5, 6, 7, 8)
} elseif ($Compact) {
    $Selected = @(5, 6, 7)
} elseif ($Only) {
    $Selected = $Only
} else {
    $Selected = @(5, 6, 7)
}
$Selected = @($Selected | Where-Object { $StepTitles.ContainsKey($_) } | Sort-Object -Unique)
if ($Selected.Count -eq 0) {
    Write-Host "没有可执行的段号，请输入 0-8，例如 -Only 5,6,7。" -ForegroundColor Red
    exit 1
}

$script:Results = @()
$script:Failed = $false
$script:Quit = $false

function Show-Section {
    param([string]$Title)
    Write-Host ""
    Write-Host ("=" * 66) -ForegroundColor DarkCyan
    Write-Host ("  " + $Title) -ForegroundColor Cyan
    Write-Host ("=" * 66) -ForegroundColor DarkCyan
}

function Pause-Section {
    param([string]$NextHint)
    if ($Auto) { return }
    $hint = if ($NextHint) { "（下一步：$NextHint）" } else { "" }
    $answer = Read-Host "按 Enter 继续$hint；输入 q 退出"
    if ($answer -eq "q") { $script:Quit = $true }
}

function Invoke-Step {
    param(
        [string]$Name,
        [scriptblock]$Block
    )
    if ($script:Quit) { return }
    $sw = [System.Diagnostics.Stopwatch]::StartNew()
    & $Block
    $code = $LASTEXITCODE
    if ($null -eq $code) { $code = 0 }
    $sw.Stop()
    $seconds = [math]::Round($sw.Elapsed.TotalSeconds, 1)
    $state = if ($code -eq 0) { "通过" } else { "退出码 $code" }
    $script:Results += [pscustomobject]@{
        步骤 = $Name
        耗时秒 = $seconds
        结果 = $state
    }
    if ($code -ne 0) {
        $script:Failed = $true
        Write-Host "！上一步返回退出码 $code，演示继续，结束时看汇总。" -ForegroundColor Yellow
    }
}

function Show-Summary {
    Write-Host ""
    Write-Host ("=" * 66) -ForegroundColor DarkCyan
    Write-Host "  演示汇总" -ForegroundColor Cyan
    Write-Host ("=" * 66) -ForegroundColor DarkCyan
    if ($script:Results.Count -gt 0) {
        $script:Results | Format-Table -AutoSize
        $total = ($script:Results | Measure-Object -Property 耗时秒 -Sum).Sum
        Write-Host ("总耗时：{0} 秒" -f $total)
    }
    if ($script:Failed) {
        Write-Host "有步骤失败，请查看上面的黄色或红色输出。" -ForegroundColor Yellow
    } else {
        Write-Host "全部步骤完成。" -ForegroundColor Green
    }
}

function Test-Prerequisites {
    Write-Host "项目根目录：$Root"
    $pyVersion = (& $PythonExe @PythonPrefix --version) 2>&1
    Write-Host "Python：$pyVersion"
    $missing = @()
    if (-not (Test-Path "data/raw/alzheimer_mri")) { $missing += "data/raw/alzheimer_mri" }
    if (-not (Test-Path "runs/train/alzheimer_mri")) { $missing += "runs/train/alzheimer_mri" }
    if ($missing.Count -gt 0) {
        Write-Host ("缺少：" + ($missing -join "、")) -ForegroundColor Yellow
        Write-Host "请先按 README 准备数据并训练，或改用机器上已有的项目副本。" -ForegroundColor Yellow
    } else {
        Write-Host "数据、训练产物、评估报告均在位。" -ForegroundColor Green
    }
}

function Invoke-Mri {
    param([string[]]$Arguments)
    & $PythonExe @PythonPrefix -m alzheimer_mri @Arguments
}

function Get-LatestTrainRun {
    param([string]$Pattern = "*")
    Get-ChildItem "runs/train/alzheimer_mri" -Directory -ErrorAction SilentlyContinue |
        Where-Object { $_.Name -like $Pattern } |
        Sort-Object Name -Descending |
        Select-Object -First 1
}

function Step-Env {
    Show-Section "0/8  环境确认"
    Test-Prerequisites
}

function Step-Entry {
    Show-Section "1/8  统一入口：版本与帮助"
    Write-Host "命令：$PythonExe $($PythonPrefix -join ' ') -m alzheimer_mri --version"
    Invoke-Step "1/8 版本与帮助" {
        Invoke-Mri @("--version")
        Invoke-Mri @("--help")
    }
}

function Step-Catalog {
    Show-Section "2/8  注册表：catalog 列出所有扩展点"
    Write-Host "命令：$PythonExe $($PythonPrefix -join ' ') -m alzheimer_mri catalog"
    Invoke-Step "2/8 catalog" { Invoke-Mri @("catalog") }
}

function Step-Prepare {
    Show-Section "3/8  数据流水线：prepare 扫描、检查、划分、发布快照"
    Write-Host "命令：$PythonExe $($PythonPrefix -join ' ') -m alzheimer_mri prepare --dataset alzheimer_mri"
    Invoke-Step "3/8 prepare" { Invoke-Mri @("prepare", "--dataset", "alzheimer_mri") }
}

function Step-Predict {
    Show-Section "4/8  推理：对 test 文件夹批量预测"
    $runDir = Get-LatestTrainRun -Pattern "*resnet18*"
    if ($null -eq $runDir) {
        Write-Host "找不到 resnet18 训练运行，跳过推理。" -ForegroundColor Yellow
        return
    }
    Write-Host "命令：$PythonExe $($PythonPrefix -join ' ') -m alzheimer_mri predict --run $($runDir.FullName) --source data/raw/alzheimer_mri/test --device $Device"
    Invoke-Step "4/8 predict" {
        Invoke-Mri @("predict", "--run", $runDir.FullName, "--source", "data/raw/alzheimer_mri/test", "--device", $Device)
    }
    $predRun = Get-ChildItem "runs/predict/alzheimer_mri" -Directory -ErrorAction SilentlyContinue |
        Sort-Object Name -Descending |
        Select-Object -First 1
    if ($null -ne $predRun) {
        Write-Host ""
        Write-Host "predictions.csv 前 6 行：" -ForegroundColor Green
        Get-Content (Join-Path $predRun.FullName "predictions.csv") -TotalCount 6
    }
}

function Step-Compare {
    Show-Section "5/8  对比：同快照、同 test 的三模型表"
    Write-Host "命令：$PythonExe $($PythonPrefix -join ' ') -m alzheimer_mri compare --dataset alzheimer_mri"
    Invoke-Step "5/8 compare" { Invoke-Mri @("compare", "--dataset", "alzheimer_mri") }
    Write-Host ""
    Write-Host "reports/alzheimer_mri/comparison.md 摘要：" -ForegroundColor Green
    Get-Content "reports/alzheimer_mri/comparison.md" -TotalCount 18
}

function Step-Gate {
    Show-Section "6/8  质量门：lint、格式检查、58 个测试"
    Write-Host "命令：$PythonExe $($PythonPrefix -join ' ') scripts/quality_gate.py"
    Invoke-Step "6/8 质量门" { & $PythonExe @PythonPrefix "scripts/quality_gate.py" }
}

function Step-Train {
    Show-Section "7/8  训练 1 轮（只跑 small_cnn 1 个 epoch）"
    $doTrain = -not $SkipTrain
    if (-not $doTrain) {
        Write-Host "已跳过训练。已有三个训练运行：" -ForegroundColor DarkGray
        Get-ChildItem "runs/train/alzheimer_mri" -Directory | Select-Object -ExpandProperty Name
        return
    }
    Write-Host "命令：$PythonExe $($PythonPrefix -join ' ') -m alzheimer_mri train --dataset alzheimer_mri --config configs/train/small_cnn.yaml --epochs 1 --num-workers 0"
    Invoke-Step "7/8 train 1 epoch" {
        Invoke-Mri @("train", "--dataset", "alzheimer_mri", "--config", "configs/train/small_cnn.yaml", "--epochs", "1", "--num-workers", "0")
    }
}

function Step-Trace {
    Show-Section "8/8  追溯：运行记录与快照指纹"
    $latestPath = "data/processed/latest.json"
    if (Test-Path $latestPath) {
        $latest = Get-Content $latestPath -Raw | ConvertFrom-Json
        Write-Host "最新快照：$($latest.snapshot)"
        Write-Host "快照指纹：$($latest.fingerprint)"
        $manifest = Get-Content (Join-Path "data/processed" $latest.snapshot "manifest.json") -Raw | ConvertFrom-Json
        Write-Host ("计数：total={0}，train={1}，val={2}，test={3}" -f $manifest.counts.total, $manifest.counts.splits.train, $manifest.counts.splits.val, $manifest.counts.splits.test)
    }
    $lastRun = Get-ChildItem "runs/train/alzheimer_mri" -Directory |
        Where-Object { Test-Path (Join-Path $_.FullName "run.yaml") } |
        Sort-Object Name -Descending |
        Select-Object -First 1
    if ($null -ne $lastRun) {
        Write-Host ""
        Write-Host "最近一次训练运行的 run.yaml（节选）：" -ForegroundColor Green
        Get-Content (Join-Path $lastRun.FullName "run.yaml") |
            Select-String -Pattern "^(stage|dataset|model|status|exit_code|elapsed_seconds|config_fingerprint|snapshot_fingerprint):" |
            ForEach-Object { $_.Line }
    }
}

$StepActions = @{
    0 = "Step-Env"
    1 = "Step-Entry"
    2 = "Step-Catalog"
    3 = "Step-Prepare"
    4 = "Step-Predict"
    5 = "Step-Compare"
    6 = "Step-Gate"
    7 = "Step-Train"
    8 = "Step-Trace"
}

try {
    for ($i = 0; $i -lt $Selected.Count; $i++) {
        if ($script:Quit) { break }
        $step = $Selected[$i]
        & $StepActions[$step]
        if ($i -lt $Selected.Count - 1 -and -not $script:Quit) {
            Pause-Section ("{0}/8 {1}" -f $Selected[$i + 1], $StepTitles[$Selected[$i + 1]])
        }
    }
} finally {
    Show-Summary
    if (-not $Auto) {
        Write-Host ""
        Read-Host "演示结束，按 Enter 关闭窗口"
    }
}
