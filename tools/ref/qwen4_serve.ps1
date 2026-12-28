# qwen4_serve.ps1 — standard launcher for Qwen4-35B-A3B-UD-Q6_K_XL on inferdna2.
#
# Two modes (both use snapshots/prefix reuse). Default -Mode auto picks fast
# for ctx <= 8192 and chat above:
#   -Mode fast: host QSA + CPU-share Q6_KxQ8_K MoE (admit=4 decode, admit=12/16
#     prompt phase for >=128 / >=512-token prompts, 6 AVX2 threads) + int8-dot Q8_0
#     head; 37 slots = ~20.9-21.9 tok/s cold short, ~26.1-26.3 repeat,
#     ~25.8-26.0 warm, ~22.9 at 128-gen with f32 QSA (Germany->Berlin; France completes "Paris. ...Spain
#     is Madrid", both coherent), or ~17.8-18.7
#     with -FastQsa q8 (France matches llama's "not London"). Host-QSA
#     snapshots give 0 ms cached repeats; Q8K hit/miss path mixing can vary
#     near-ties on repeat. Prefill: p61 ~2.8-3.3 s, p257 13.93 s, p617 37.7 s;
#     for prompts >~150 tokens use -Mode chat (batch prefill: 13.24 / 30.6 s).
#   -Mode chat: GPU-decided Q6_K MoE + GPU QSA (q8_0 K/V) + Q8 PLE; 41 slots
#     quiet = 18.1 tok/s (36 = 17.7; 38 = 17.9-18.0); q8 branches match
#     llama; exact repeats; best for long context / strict parity. -HeadQ6
#     re-quantizes the output head to Q6_K (-117.5 MiB) and lets 38-41 slots
#     fit under tighter free VRAM (38 at ~6.2 GiB free = 17.4 tok/s, 41 at
#     ~7.0 GiB = 17.8 tok/s; greedy ids identical on Germany/France).
# The launcher:
#   1. picks a safe INF_QWEN4_CACHE_SLOTS for the requested --ctx and free VRAM,
#   2. starts `inferdna2 serve` with an explicit --ctx,
#   3. watches stderr for the silent CPU fallback (`init failed ... keeping CPU
#      path`) and for an unexpected GPU-QSA allocation fallback (ctx <= 131072),
#      retrying with fewer slots (never serving from the 0.3 tok/s CPU ref),
#   4. waits for /health, prints the URL and expected numbers,
#   5. only ever stops the child it started itself.
#
#   .\qwen4_serve.ps1 -DryRun
#   .\qwen4_serve.ps1                                  # auto: ctx 4096 -> fast (~21 cold / ~26 repeat, snapshots); short prompts
#   .\qwen4_serve.ps1 -Mode chat                       # parity/long prompts: GPU QSA+MoE, 36 slots = 17.7 t/s, exact repeats
#   .\qwen4_serve.ps1 -Mode fast -FastQsa q8           # host QSA q8-emulated: France/llama near-tie; 17.8-18.7 t/s
#   .\qwen4_serve.ps1 -Ctx 32768 -Slots 24             # GPU QSA 400 MiB
#   .\qwen4_serve.ps1 -Ctx 65536 -Slots 24             # GPU QSA 800 MiB (24 slots; 32 does not fit)
#   .\qwen4_serve.ps1 -Ctx 131072 -Slots 20            # GPU QSA 1600 MiB (20 or 16 slots; 24 does not fit)
#   .\qwen4_serve.ps1 -QsaKv f16 -Slots 36             # chat: near-lossless f32/f16 QSA
#   .\qwen4_serve.ps1 -Ctx 262144                      # host f32 QSA fallback (slower, no snapshots)
#
# Notes: ctx > 131072 has no GPU QSA (QSA_MAX_CTX=131072); it falls back to f32
# host QSA (valid reference, slower at long positions, no snapshots). At
# ctx 65536 GPU QSA takes 800 MiB (24 slots); at 131072 it takes 1600 MiB
# (20 slots quiet, 16 safe). MTP is
# not wired yet; see tools/ref/qwen4_q6xl_standard_report.md and
# tools/ref/q4_bench_report.md for measurements and caveats.
param(
    [string]$Model = "c:\llm\Qwen4-35B-A3B-UD-Q6_K_XL-00001-of-00002.gguf",
    [string]$Binary = "S:\work\inf\target\release\inferdna2.exe",
    [int]$Ctx = 4096,
    [int]$Port = 8080,
    [ValidateSet("auto", "chat", "fast")][string]$Mode = "auto",   # auto: fast for ctx<=8192, chat above; chat: GPU QSA+parity; fast: host QSA+CPU-share
    [ValidateSet("f32", "q8")][string]$FastQsa = "f32",    # fast mode host-QSA K/V: f32 (speed) or q8 (llama-like near-ties)
    [string]$Slots = "auto",           # auto | 24 | 32 | 36 | 37 | 38 | 41 (claim caps at the free-VRAM budget)
    [ValidateSet("q8_0", "f16")][string]$QsaKv = "q8_0",
    [string]$HostAddr = "127.0.0.1",
    [string]$LogDir = (Join-Path $PSScriptRoot "logs"),
[switch]$AllowHostQsa,             # accept f32 host-QSA fallback even for ctx <= 131072
    [switch]$HeadQ6,               # chat: re-quantize Q8_0 output head to Q6_K (-117.5 MiB; 38-slot headroom; ids tested identical)
    [switch]$Hybrid,               # chat: row-split hybrid GDN MoE (odd rows CPU mmap, even rows GPU cache; needs 36 slots)
    [switch]$BatchCpuMoe,          # chat: force batch CPU MoE for all layers (auto at <=12 slots is implicit)
    [switch]$DryRun
)
$ErrorActionPreference = "Stop"

function Get-FreeVramMb {
    try {
        $s = (Get-Counter '\GPU Adapter Memory(*)\Dedicated Usage' -ErrorAction Stop).CounterSamples |
            Where-Object { $_.InstanceName -match '129d1|phys_0' } |
            Sort-Object CookedValue -Descending | Select-Object -First 1
        $used = [math]::Round($s.CookedValue / 1MB)
        return @{ Used = $used; Free = 8192 - $used }
    } catch { return @{ Used = $null; Free = $null } }
}

# Measured model GPU footprints (Q6_K_XL, Q8 PLE + q8 QSA, ~1.0-1.2 GiB desktop):
#   24 slots ~5.2 GiB, 32 slots ~5.55 GiB, 36 slots ~5.9 GiB, 37 slots ~6.0 GiB.
#   41 slots fits on a quiet desktop (free >= ~7.0 GiB before load); 38 fits
#   at ~6.2 GiB with -HeadQ6 (Q6_K head 398 MiB vs 515 MiB), and 36 at
#   ~6.3 GiB without it. ctx 32768 adds ~400 MiB QSA;
#   ctx 65536 adds ~800 MiB QSA (24 slots only); ctx 131072 adds ~1600 MiB
#   (20 slots quiet, 16 safe).
function Pick-Candidates([string]$req, [int]$ctx, [int]$freeMb, [string]$mode, [bool]$headQ6) {
    if ($req -ne "auto") {
        $n = [int]$req
        $list = @($n)
        if ($n -ge 41) { $list += @(41, 38, 36, 32, 24) }
        elseif ($n -ge 38) { $list += @(36, 32, 24) }
        elseif ($n -ge 36) { $list += @(32, 24) }
        elseif ($n -gt 24) { $list += @(24) }
        return $list
    }
    if ($ctx -gt 131072) {
        # host QSA fallback: keep 32 slots for cache hits when possible
        if ($freeMb -eq $null) { return @(32, 24) }
        if ($freeMb -ge 6200) { return @(32, 24) }
        if ($freeMb -ge 5400) { return @(24) }
        return @(24)
    }
    if ($ctx -gt 65536) {
        # GPU QSA state is 1600 MiB at 131072: 20 slots fits quiet (~5.9 GiB),
        # 16 slots is the safe fallback; 24 slots fails QSA allocation.
        if ($freeMb -ne $null -and $freeMb -ge 6800) { return @(20, 16) }
        return @(16)
    }
    if ($ctx -gt 32768) {
        # GPU QSA state is 800 MiB at 65536: 24 slots fits quiet (~5.5 GiB);
        # 32 slots exceeds the budget (QSA alloc fails -> host fallback).
        if ($freeMb -ne $null -and $freeMb -ge 7300) { return @(32, 24) }
        return @(24)
    }
    if ($ctx -gt 16384) {
        # GPU QSA state ~400 MiB at 32768: 24 slots is the safe fit; 32 may fit quiet
        if ($freeMb -ne $null -and $freeMb -ge 6600) { return @(32, 24) }
        return @(24)
    }
    if ($ctx -gt 4096) {
        if ($freeMb -ne $null -and $freeMb -ge 6900) { return @(36, 32, 24) }
        if ($freeMb -ne $null -and $freeMb -ge 6300) { return @(32, 24) }
        return @(24, 32)
    }
    if ($freeMb -eq $null) { return @(32, 24) }
    if ($mode -eq "fast") {
        # host QSA: no 50 MiB QSA state, so 37 fits at a lower free threshold
        if ($freeMb -ge 6800) { return @(37, 36, 32, 24) }
        if ($freeMb -ge 6300) { return @(36, 32, 24) }
        if ($freeMb -ge 5900) { return @(32, 24) }
        if ($freeMb -ge 5200) { return @(24) }
        return @(24)
    }
    if ($headQ6) {
        # Q6_K output head (-117.5 MiB) + staging reuse: 38 slots fit at
        # ~6.2 GiB free (tested at free 6371 MB: 38 x 3.74 GiB cache + 398 MiB
        # head); 41 slots fit at ~7.0 GiB free (tested at free 7252 MB).
        # 38 gives 17.4 t/s at 128-gen; 41 gives 17.8 t/s, ids identical to
        # the Q8 int8 head.
        if ($freeMb -ge 7000) { return @(41, 38, 36, 32, 24) }
        if ($freeMb -ge 6200) { return @(38, 36, 32, 24) }
        if ($freeMb -ge 5900) { return @(36, 32, 24) }
        if ($freeMb -ge 5200) { return @(32, 24) }
        return @(24)
    }
    if ($freeMb -ge 7000) { return @(41, 38, 36, 32, 24) }
    if ($freeMb -ge 6500) { return @(38, 36, 32, 24) }
    if ($freeMb -ge 6300) { return @(36, 32, 24) }
    if ($freeMb -ge 5900) { return @(32, 24) }
    if ($freeMb -ge 5200) { return @(24) }
    return @(24)
}

if (-not (Test-Path $Binary)) { Write-Error "[qwen4] binary not found: $Binary"; exit 1 }
if (-not (Test-Path $Model)) { Write-Error "[qwen4] model not found: $Model"; exit 1 }

$modeReq = $Mode
if ($Mode -eq "auto") { $Mode = if ($Ctx -le 8192) { "fast" } else { "chat" } }
$vram = Get-FreeVramMb
$candidates = Pick-Candidates $Slots $Ctx $vram.Free $Mode ([bool]$HeadQ6)
if ($candidates.Count -eq 0) { $candidates = @(24) }

$env:INF_QWEN4_HOST_MOE = $null
$env:INF_QWEN4_HOST_QSA = $null
$env:INF_QWEN4_HOST_MOE_GPU_QSA = $null
$env:INF_QWEN4_CPU_SHARE = $null
$env:INF_QWEN4_HEAD_Q6 = if ($HeadQ6) { "1" } else { $null }
$env:INF_QWEN4_BATCH_HYBRID = if ($Hybrid) { "1" } else { $null }
$env:INF_QWEN4_BATCH_CPU_MOE = if ($BatchCpuMoe) { "auto" } else { $null }
if ($Mode -eq "fast") {
    $env:INF_QWEN4_HOST_MOE = "1"
    $env:INF_QWEN4_CPU_SHARE = "1"
    $env:INF_QWEN4_QSA_HOST_Q8 = if ($FastQsa -eq "q8") { "1" } else { "0" }
    # int8-dot Q8_0 head: ~+2-3 % decode, Germany/France near-ties preserved
    # (GDN dense int8 flips Germany, so head only). Set to 0 to force f32 head.
    if (-not $env:INF_QWEN4_DENSE_I8) { $env:INF_QWEN4_DENSE_I8 = "head" }
} else {
    # chat/default: GPU-decided Q6_K MoE + GPU QSA + snapshots
    $env:INF_QWEN4_QSA_HOST_Q8 = $null
    $env:INF_QWEN4_DENSE_I8 = $null
}
if ($QsaKv -eq "f16") { $env:INF_QWEN4_QSA_KV = "f16" }
else { $env:INF_QWEN4_QSA_KV = $null }
New-Item -ItemType Directory -Force -Path $LogDir | Out-Null

Write-Host ("[qwen4] binary : {0}" -f $Binary)
Write-Host ("[qwen4] model  : {0}" -f $Model)
Write-Host ("[qwen4] config : mode={0} req={1} fast_qsa={2} ctx={3} qsa_kv={4} head_q6={5} hybrid={6} batch_cpu_moe={7} slot_candidates=[{8}] free_vram={9} MB" -f $Mode, $modeReq, $FastQsa, $Ctx, $QsaKv, [bool]$HeadQ6, [bool]$Hybrid, [bool]$BatchCpuMoe, ($candidates -join ","), $vram.Free)
if ($Ctx -gt 131072) {
    Write-Host "[qwen4] note: ctx > 131072 has no GPU QSA; using f32 host QSA (valid reference, slower at long positions, no snapshots)."
}
if ($DryRun) { exit 0 }

$env:INF_QWEN4_CACHE_SLOTS = "$($candidates[0])"
$url = "http://{0}:{1}" -f $HostAddr, $Port
foreach ($slots in $candidates) {
    $env:INF_QWEN4_CACHE_SLOTS = "$slots"
    $errLog = Join-Path $LogDir ("qwen4_ctx{0}_s{1}_qsa{2}.stderr.log" -f $Ctx, $slots, $QsaKv)
    $outLog = Join-Path $LogDir ("qwen4_ctx{0}_s{1}_qsa{2}.stdout.log" -f $Ctx, $slots, $QsaKv)
    Remove-Item $errLog, $outLog -ErrorAction SilentlyContinue
    $argsList = @("serve", $Model, "--ctx", "$Ctx", "--port", "$Port")
    $proc = Start-Process -FilePath $Binary -ArgumentList $argsList -PassThru -NoNewWindow `
        -RedirectStandardError $errLog -RedirectStandardOutput $outLog
    Write-Host ("[qwen4] launched pid={0} slots={1} log={2}" -f $proc.Id, $slots, $errLog)

    $ready = $false; $bad = $null; $qsaHost = $false; $qsaAllocOk = $false; $loadS = $null
    $deadline = (Get-Date).AddSeconds(180)
    while ((Get-Date) -lt $deadline) {
        Start-Sleep -Milliseconds 500
        if ($proc.HasExited) { $bad = "exited rc=$($proc.ExitCode)"; break }
        $txt = if (Test-Path $errLog) { (Get-Content $errLog -Raw -ErrorAction SilentlyContinue) -join "`n" } else { "" }
        if ($txt -match 'init failed|CPU reference backend|keeping CPU path') { $bad = "GPU init failed -> CPU fallback"; break }
        if ($txt -match 'PLE pipeline init failed') { $bad = "GPU PLE state alloc failed -> 10 ms/token host PLE fallback"; break }
        $lm = [regex]::Match([string]$txt, 'ready in ([0-9.]+)s')
        if ($lm.Success) { $loadS = [double]$lm.Groups[1].Value }
        if ($txt -match 'QSA GPU attention: ctx=\d+, \d+ MiB') { $qsaAllocOk = $true }
        if ($txt -match 'QSA GPU attention: state alloc failed') { $qsaHost = $true }
        if ($Mode -ne "fast" -and $Ctx -le 131072 -and $qsaHost -and -not $AllowHostQsa) { $bad = "GPU QSA state alloc failed -> host f32 QSA fallback"; break }
        if ($Mode -eq "fast" -or $qsaAllocOk -or $Ctx -gt 131072 -or ($AllowHostQsa -and $qsaHost)) {
            try {
                $h = Invoke-RestMethod -Uri ("{0}/health" -f $url) -TimeoutSec 2
                if ($h.status -eq "ok") { $ready = $true; break }
            } catch { }
        }
    }
    if ($ready -and -not $bad) {
        if ($Mode -eq "fast") {
            $exp = if ($FastQsa -eq "f32") {
                if ($slots -ge 37) { "~20.9-21.9 tok/s cold short, ~25.8-26.3 tok/s warm/repeat (22.9 at 128-gen; snapshots on)" } elseif ($slots -ge 36) { "~19.5-20 tok/s cold short, ~24 tok/s warm/repeat" } else { "~18 tok/s cold short" }
            } else {
                if ($slots -ge 37) { "~17.8-18.7 tok/s short decode (snapshots on; admit=4)" } else { "~17-18 tok/s short decode" }
            }
            Write-Host ("[qwen4] READY {0}  pid={1} slots={2} ctx={3} mode=fast qsa=host-{4} load={5}s" -f $url, $proc.Id, $slots, $Ctx, $FastQsa, $loadS)
            Write-Host ("[qwen4] expected: {0}; host QSA + CPU-share Q8K MoE; prefix snapshots ON (repeat ~0 ms; Q8K hit/miss near-ties may vary). Germany->Berlin; France->'Paris. ... Spain is Madrid' (both coherent; -FastQsa q8 gives llama's 'France is not London')." -f $exp)
        } else {
            $exp = if ($slots -ge 37) { "~17.9 tok/s short decode (55.7 ms/step)" } elseif ($slots -ge 36) { "~17.7 tok/s short decode (56.5 ms/step)" } elseif ($slots -ge 32) { "~16.8 tok/s short decode (59.6 ms/step)" } else { "~14-16 tok/s short decode" }
            if ($Ctx -gt 131072) { $exp = "host f32 QSA; slower at long positions; no snapshots" }
            Write-Host ("[qwen4] READY {0}  pid={1} slots={2} ctx={3} mode=chat qsa={4} load={5}s" -f $url, $proc.Id, $slots, $Ctx, $(if ($qsaAllocOk) { "gpu-" + $QsaKv } else { "host-f32" }), $loadS)
            Write-Host ("[qwen4] expected: {0}; p61 cold prefill ~3 s, repeat cached=61 (~0 ms); snapshot prefix reuse ON." -f $exp)
        }
        Write-Host ("[qwen4] caveat: near-tie prompts can differ between q8_0 (llama-like) and f32/f16; use -QsaKv f16 -Slots 36 for f16.")
        Write-Host ("[qwen4] Ctrl+C stops this wrapper; server PID {0} (stop with: Stop-Process -Id {0})" -f $proc.Id)
        Wait-Process -Id $proc.Id
        exit 0
    }
    Write-Warning ("[qwen4] slots={0} failed: {1}" -f $slots, $bad)
    if (-not $proc.HasExited) { Stop-Process -Id $proc.Id -Force -ErrorAction SilentlyContinue }
    if ($bad -like "exited rc=*") { exit 1 }
    Start-Sleep -Seconds 2
}
Write-Error "[qwen4] could not start GPU path; refusing to serve from the CPU reference. Close GPU apps or try -Slots 24 / -Ctx 4096."
exit 1
