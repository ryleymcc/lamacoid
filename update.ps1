# Invoked by updater.py after the download has passed verification.
$ErrorActionPreference = 'Stop'
$target = $env:LAMACOID_TARGET
$staged = $env:LAMACOID_STAGED
$backup = $staged + '.previous'
$replaced = $false
if (-not $target -or -not $staged -or -not $env:LAMACOID_PID -or -not $env:LAMACOID_HASH) {
    throw 'Start the update from Lamacoid Generator.'
}

try {
    $app = Get-Process -Id ([int]$env:LAMACOID_PID) -ErrorAction SilentlyContinue
    if ($app -and -not $app.WaitForExit(60000)) {
        throw 'The current app is still running. Close other instances and retry.'
    }
    $sha = [Security.Cryptography.SHA256]::Create()
    $stream = [IO.File]::OpenRead($staged)
    try {
        $digest = [BitConverter]::ToString($sha.ComputeHash($stream)).Replace('-', '')
    } finally {
        $stream.Dispose()
        $sha.Dispose()
    }
    if ($digest -ne $env:LAMACOID_HASH) {
        throw 'The staged file failed verification.'
    }

    # The PyInstaller parent can retain the EXE lock while it cleans up.
    $deadline = [DateTime]::UtcNow.AddSeconds(30)
    while (-not $replaced) {
        try {
            [System.IO.File]::Replace($staged, $target, $backup)
            $replaced = $true
        } catch {
            if ([DateTime]::UtcNow -ge $deadline) { throw }
            Start-Sleep -Milliseconds 300
        }
    }
    $process = Start-Process -FilePath $target -WorkingDirectory ([IO.Path]::GetDirectoryName($target)) -PassThru
    if ($process.WaitForExit(6000) -and $process.ExitCode -ne 0) {
        throw 'The updated application failed to start.'
    }
    Remove-Item -LiteralPath $backup -ErrorAction SilentlyContinue
} catch {
    $reason = $_.Exception.Message
    if ($replaced -and (Test-Path -LiteralPath $backup)) {
        try {
            [IO.File]::Replace($backup, $target, $staged)
        } catch {
            $reason += ' The previous executable is at ' + $backup
        }
    }
    $message = 'Update failed. ' + $reason
    [IO.File]::WriteAllText($target + '.update-error.txt', $message)
    Add-Type -AssemblyName System.Windows.Forms
    [void][System.Windows.Forms.MessageBox]::Show($message, 'Lamacoid Generator')
    exit 1
} finally {
    if (Test-Path -LiteralPath $staged) {
        Remove-Item -LiteralPath $staged -ErrorAction SilentlyContinue
    }
}
