# Install llvq on Windows from a prebuilt zip, the twin of llvq-runtime/install.sh.
#
# UNVERIFIED: written 2026-12-13 on a Mac, never run. No Windows archive exists yet (docs/windows.md, section 3).
# Step 12 of the checklist in docs/windows.md is its first run, on a clean Windows VM that holds the driver only.
#
#   powershell -ExecutionPolicy Bypass -File install.ps1 [-Flavor <name>] [-Url <zip>] [-Sha256 <hex>]
#                                                        [-Prefix <dir>] [-MinDriver 551.78] [-SkipGpuCheck]
#
# What it does:
#   1. picks the flavor: windows-x86_64-cuda when nvidia-smi reports a driver of at least -MinDriver and a card of
#      compute capability 8.9 or newer, windows-x86_64-cpu otherwise, with the reason printed. -Flavor names one;
#      a named CUDA flavor is refused, not replaced, when the check fails;
#   2. downloads the zip of release v$Version for that flavor, or takes -Url (https:// or a local path), and checks
#      its SHA-256 (-Sha256, or the file <url>.sha256);
#   3. unpacks it to -Prefix (default %LOCALAPPDATA%\Programs\llvq) through a staging directory, checks that the new
#      llvq.exe starts before it replaces anything, and adds the directory to the user's PATH.
#
# The CUDA zip carries llvq.exe and the CUDA DLLs it loads (NVRTC, cuBLAS, cuBLASLt, cuRAND, cudart, under
# Attachment A of the CUDA EULA) beside it, and the NVIDIA notice in licenses\. The driver (nvcuda.dll) is the one
# thing it cannot carry. The CPU zip carries llvq.exe alone.
[CmdletBinding()]
param(
    [string]$Version = "0.1.5",
    [string]$Flavor = "",
    [string]$Url = "",
    [string]$Sha256 = "",
    [string]$Prefix = (Join-Path $env:LOCALAPPDATA "Programs\llvq"),
    [version]$MinDriver = "551.78",
    [switch]$SkipGpuCheck
)
$ErrorActionPreference = "Stop"
Set-StrictMode -Version Latest

function Say([string]$m) { [Console]::Error.WriteLine("llvq install: $m") }
function Die([string]$m) { Say $m; exit 1 }

if (-not [Environment]::Is64BitOperatingSystem -or $env:PROCESSOR_ARCHITECTURE -ne "AMD64") {
    Die "Windows on $($env:PROCESSOR_ARCHITECTURE): archives exist for x86_64 only"
}
$Flavors = @("windows-x86_64-cuda", "windows-x86_64-cpu")

# --- the driver and the card, for the CUDA flavor ---------------------------------------------------------------------
# Returns $null when this machine can run the CUDA zip, the reason otherwise.
function CudaRefusal {
    $smi = Get-Command nvidia-smi -ErrorAction SilentlyContinue
    if (-not $smi) {
        return "no nvidia-smi: the NVIDIA driver is not installed. Install driver $MinDriver or newer from nvidia.com, " +
               "reboot, then run this again. The CUDA toolkit is NOT needed."
    }
    $row = & $smi.Source --query-gpu=driver_version,compute_cap,name --format=csv,noheader 2>$null | Select-Object -First 1
    if ($LASTEXITCODE -ne 0 -or -not $row) { return "nvidia-smi lists no GPU, or the driver does not answer" }
    $f = $row.Split(",") | ForEach-Object { $_.Trim() }
    if ($f.Count -lt 3) { return "cannot read nvidia-smi's line: '$row'" }
    try { $driver = [version]$f[0]; $cap = [version]$f[1] } catch { return "cannot read the driver or the compute capability: '$row'" }
    if ($driver -lt $MinDriver) {
        return "NVIDIA driver $driver is older than $MinDriver, which the CUDA zip's CUDA 12.4 libraries need. " +
               "Update the driver, then run this again."
    }
    if ($cap -lt [version]"8.9") {
        return "$($f[2]) is compute capability $cap. The CUDA zip runs on 8.9 and newer (RTX 40xx, RTX 50xx): its " +
               "kernels are compiled for sm_89."
    }
    Say "GPU: $($f[2]), compute capability $cap, driver $driver"
    return $null
}

if ($Flavor) {
    if ($Flavors -notcontains $Flavor) { Die "-Flavor $Flavor is not a Windows flavor: $($Flavors -join ', ')" }
    if ($Flavor -eq "windows-x86_64-cuda" -and -not $SkipGpuCheck) {
        $why = CudaRefusal
        if ($why) { Die $why }
    }
} elseif ($SkipGpuCheck) {
    $Flavor = "windows-x86_64-cuda"
} else {
    $why = CudaRefusal
    if ($why) {
        Say $why
        Say "installing the CPU flavor instead. -Flavor windows-x86_64-cuda refuses with the reason instead of falling back."
        $Flavor = "windows-x86_64-cpu"
    } else {
        $Flavor = "windows-x86_64-cuda"
    }
}
Say "archive flavor $Flavor"

# --- the archive ------------------------------------------------------------------------------------------------------
if (-not $Url) { $Url = "https://github.com/pjmalandrino/llvq-tetra/releases/download/v$Version/llvq-$Version-$Flavor.zip" }
$tmp = Join-Path ([IO.Path]::GetTempPath()) ("llvq-install-" + [Guid]::NewGuid())
New-Item -ItemType Directory -Path $tmp | Out-Null
try {
    $zip = Join-Path $tmp "llvq.zip"
    if ($Url -match '^https://') {
        Say "downloading $Url"
        Invoke-WebRequest -Uri $Url -OutFile $zip -UseBasicParsing
        if (-not $Sha256) {
            $Sha256 = ((Invoke-WebRequest -Uri "$Url.sha256" -UseBasicParsing).Content -split '\s+')[0]
        }
    } elseif (Test-Path -LiteralPath $Url -PathType Leaf) {
        Copy-Item -LiteralPath $Url -Destination $zip
        if (-not $Sha256 -and (Test-Path -LiteralPath "$Url.sha256")) {
            $Sha256 = ((Get-Content -LiteralPath "$Url.sha256" -Raw) -split '\s+')[0]
        }
    } else {
        Die "-Url $Url is neither an https:// address nor a file"
    }
    if (-not $Sha256) { Die "no -Sha256 and no $Url.sha256: refusing an archive whose digest is unknown" }
    $got = (Get-FileHash -LiteralPath $zip -Algorithm SHA256).Hash.ToLowerInvariant()
    if ($got -ne $Sha256.ToLowerInvariant()) { Die "sha256 mismatch: the archive is $got, expected $Sha256. Nothing was installed." }
    Say "sha256 $got"

    $x = Join-Path $tmp "x"
    Expand-Archive -LiteralPath $zip -DestinationPath $x
    $src = Join-Path $x "llvq"
    if (-not (Test-Path -LiteralPath (Join-Path $src "llvq.exe"))) { Die "the archive has no llvq\llvq.exe" }
    $flavorFile = Join-Path $src "FLAVOR"
    if (Test-Path -LiteralPath $flavorFile) {
        $gotFlavor = (Get-Content -LiteralPath $flavorFile -Raw).Trim()
        if ($gotFlavor -ne $Flavor) { Die "the archive is built for $gotFlavor, this machine was given $Flavor" }
    }

    # --- install: the new binary must start before it replaces anything ----------------------------------------------
    $new = "$Prefix.new"
    if (Test-Path -LiteralPath $new) { Remove-Item -LiteralPath $new -Recurse -Force }
    New-Item -ItemType Directory -Path (Split-Path -Parent $Prefix) -Force | Out-Null
    Copy-Item -LiteralPath $src -Destination $new -Recurse
    $kept = if (Test-Path -LiteralPath $Prefix) { "the previous install in $Prefix is untouched" } else { "nothing was installed" }
    $out = & (Join-Path $new "llvq.exe") --version 2>&1
    if ($LASTEXITCODE -ne 0) {
        Remove-Item -LiteralPath $new -Recurse -Force
        # 0xC0000135 is STATUS_DLL_NOT_FOUND: a DLL of the zip, or nvcuda.dll of the driver, is missing.
        Die "the new llvq.exe does not start (exit $LASTEXITCODE): $out; $kept"
    }
    if (Test-Path -LiteralPath $Prefix) { Remove-Item -LiteralPath $Prefix -Recurse -Force }
    Move-Item -LiteralPath $new -Destination $Prefix
    Say "$out"

    $userPath = [Environment]::GetEnvironmentVariable("Path", "User")
    $parts = if ($userPath) { $userPath.Split(";") } else { @() }
    if ($parts -notcontains $Prefix) {
        [Environment]::SetEnvironmentVariable("Path", (($parts + $Prefix) | Where-Object { $_ }) -join ";", "User")
        Say "added $Prefix to your PATH; open a new terminal to use llvq"
    }
    Say "installed in $Prefix. Models go to %LOCALAPPDATA%\llvq unless LLVQ_HOME names another directory."
    if ($Flavor -eq "windows-x86_64-cuda") {
        Say ("NVIDIA Control Panel > Manage 3D settings > Program Settings > llvq.exe > CUDA - Sysmem Fallback Policy: " +
            "Prefer No Sysmem Fallback keeps a model that does not fit from running in system memory (docs/windows.md).")
    }
} finally {
    Remove-Item -LiteralPath $tmp -Recurse -Force -ErrorAction SilentlyContinue
}
