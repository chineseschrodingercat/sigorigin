[CmdletBinding()]
param()
$ErrorActionPreference = 'Stop'
if ($env:OS -ne 'Windows_NT') { throw 'This setup uses Windows DPAPI.' }
$account = Read-Host 'CIBERSORTx registered institutional email'
if ([string]::IsNullOrWhiteSpace($account) -or $account -notmatch '^[^\s@]+@[^\s@]+\.[^\s@]+$') { throw 'Enter your registered institutional email.' }
$secret = Read-Host 'Stanford container token (hidden input)' -AsSecureString
if ($secret.Length -lt 1) { throw 'No token supplied.' }
$cred = [PSCredential]::new($account.Trim(), $secret)
$store = Join-Path ([Environment]::GetFolderPath('LocalApplicationData')) 'CIBERSORTx-IMvigor210'
$null = New-Item -ItemType Directory -Path $store -Force
$dest = Join-Path $store 'runtime.credential.xml'
$tmp = Join-Path $store ("credential-"+[guid]::NewGuid()+".tmp")
try {
    $cred | Export-Clixml -LiteralPath $tmp
    $verify = Import-Clixml -LiteralPath $tmp
    if ($verify.UserName -ne $cred.UserName -or $verify.Password.Length -ne $cred.Password.Length) { throw 'Credential save verification failed.' }
    Move-Item -LiteralPath $tmp -Destination $dest -Force
    Write-Output 'Saved for the current Windows user on this computer.'
} finally {
    if (Test-Path -LiteralPath $tmp) {Remove-Item -LiteralPath $tmp}
    $secret.Dispose()
}
