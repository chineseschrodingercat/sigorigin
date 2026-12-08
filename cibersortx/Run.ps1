[CmdletBinding()]
param(
    [ValidateSet('Check','Setup','Observed','HiRes','Pilot','All')]
    [string]$Stage='Check',
    [string]$LM10=(Join-Path $PSScriptRoot 'incoming/LM10.tsv'),
    [switch]$WaitForLM10
)
$ErrorActionPreference='Stop'
$taskPython=(Get-Command python -CommandType Application -ErrorAction Stop | Select-Object -First 1).Source
$script=Join-Path $PSScriptRoot 'run.py'
$taskArgs=@($script,$Stage.ToLowerInvariant(),'--lm10',$LM10)
if ($Stage -in 'Check','Setup') { & $taskPython @taskArgs; exit $LASTEXITCODE }
$credentialPath=Join-Path ([Environment]::GetFolderPath('LocalApplicationData')) 'CIBERSORTx-IMvigor210/runtime.credential.xml'
if (!(Test-Path -LiteralPath $credentialPath)) {throw 'Run Configure-Token.ps1 first.'}
if ($WaitForLM10 -and !(Test-Path -LiteralPath $LM10 -PathType Leaf)) {
    Write-Output "Waiting for $LM10. Copy as .part, then rename to the final filename. Ctrl+C cancels."
    while (!(Test-Path -LiteralPath $LM10 -PathType Leaf)) {Start-Sleep -Seconds 10}
}
$cred=Import-Clixml -LiteralPath $credentialPath
$prevUser=$env:CSX_ACCOUNT
$prevToken=$env:CSX_TOKEN
try {
    $env:CSX_ACCOUNT=$cred.UserName
    $env:CSX_TOKEN=$cred.GetNetworkCredential().Password
    & $taskPython @taskArgs
    $status=$LASTEXITCODE
} finally {
    $env:CSX_ACCOUNT=$prevUser
    $env:CSX_TOKEN=$prevToken
}
exit $status
