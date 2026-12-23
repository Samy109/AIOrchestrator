# Runs a script from stdin that may only work with text and files inside the project folder.
# The script is parsed first and refused if it uses any command outside a fixed list. It then runs in PowerShell's
# constrained language mode, which has no .NET, COM or Win32 access, with path-checked versions of the file commands.
# A path outside the project ends the process, so a script cannot suppress the error and go on.
param([Parameter(Mandatory)][string]$Root, [Parameter(Mandatory)][string]$ControlFiles)

$ErrorActionPreference = 'Stop'
$utf8 = New-Object System.Text.UTF8Encoding $false
[Console]::OutputEncoding = $utf8
$code = (New-Object System.IO.StreamReader([Console]::OpenStandardInput(), $utf8)).ReadToEnd()

function Deny([string]$Why) {
    [Console]::Error.WriteLine("Blocked: $Why. Scripts may only work with text and files inside the project folder.")
    exit 77
}

$readCommands = 'Get-Content', 'Get-ChildItem', 'Get-Item', 'Test-Path', 'Resolve-Path', 'Set-Location', 'Push-Location',
    'Select-String', 'Import-Csv'
$writeCommands = 'Set-Content', 'Add-Content', 'Clear-Content', 'New-Item', 'Remove-Item', 'Copy-Item', 'Move-Item',
    'Rename-Item', 'Out-File', 'Export-Csv'
$plainCommands = 'Get-Location', 'Pop-Location', 'Join-Path', 'Split-Path', 'Select-Object', 'Where-Object', 'ForEach-Object',
    'Sort-Object', 'Group-Object', 'Measure-Object', 'Compare-Object', 'Get-Unique', 'Get-Member', 'Format-Table',
    'Format-List', 'Format-Wide', 'Format-Custom', 'Out-String', 'Out-Null', 'Out-Default', 'Out-Host', 'Write-Output',
    'Write-Host', 'Write-Error', 'Write-Warning', 'Write-Verbose', 'ConvertFrom-Json', 'ConvertTo-Json', 'ConvertFrom-Csv',
    'ConvertTo-Csv', 'Get-Date', 'New-TimeSpan', 'Get-Random', 'Start-Sleep', 'Set-StrictMode'
$allowed = $readCommands + $writeCommands + $plainCommands

# -- Read the script before running any of it --
$tokens = $problems = $null
$ast = [System.Management.Automation.Language.Parser]::ParseInput($code, [ref]$tokens, [ref]$problems)
if ($problems) {
    [Console]::Error.WriteLine(($problems | ForEach-Object { "Line $($_.Extent.StartLineNumber): $($_.Message)" }) -join "`n")
    exit 1
}
$own = @($ast.FindAll({ $args[0] -is [System.Management.Automation.Language.FunctionDefinitionAst] }, $true) | ForEach-Object Name)
foreach ($name in $own) {
    if ($allowed -contains $name -or $name -match '[\\:]|^Test-ProjectPath$') { Deny "redefining $name" }
}
foreach ($node in $ast.FindAll({ $true }, $true)) {
    switch ($node.GetType().Name) {
        'CommandAst' {
            $name = $node.GetCommandName()
            if (-not $name) {
                if ($node.CommandElements[0] -is [System.Management.Automation.Language.ScriptBlockExpressionAst]) { break }
                Deny "running a command whose name is computed ($($node.CommandElements[0].Extent.Text))"
            }
            $alias = Get-Alias -Name ([WildcardPattern]::Escape($name)) -ErrorAction SilentlyContinue
            $resolved = if ($alias) { $alias.Definition } else { $name }
            if ($allowed -notcontains $resolved -and $own -notcontains $name) { Deny "the command $name" }
        }
        'FileRedirectionAst' {
            if ($node.Location.Extent.Text -ne '$null') { Deny 'writing with > (use Set-Content or Out-File)' }
        }
        'VariableExpressionAst' {
            $drive = $node.VariablePath.DriveName
            if ($drive -and $drive -ne 'env') { Deny "the path variable $($node.Extent.Text)" }
            if ($node.VariablePath.UserPath -match '(^|:)(PSDefaultParameterValues|ExecutionContext)$') { Deny "the variable $($node.Extent.Text)" }
        }
        'SwitchStatementAst' { if ($node.Flags -band [System.Management.Automation.Language.SwitchFlags]::File) { Deny 'switch -File' } }
        { $_ -in 'UsingStatementAst', 'TypeDefinitionAst', 'ConfigurationDefinitionAst', 'DynamicKeywordStatementAst' } { Deny 'using, class or configuration' }
    }
}

# -- A session with only those commands, where file commands check their paths --
$session = [System.Management.Automation.Runspaces.InitialSessionState]::CreateDefault2()
$session.ImportPSModule(@('Microsoft.PowerShell.Management', 'Microsoft.PowerShell.Utility'))
$space = [runspacefactory]::CreateRunspace($Host, $session)
$space.Open()
$setup = [powershell]::Create()
$setup.Runspace = $space
[void]$setup.AddScript({
    param($Root, $ControlFiles, $ReadCommands, $WriteCommands)
    Set-Location -LiteralPath $Root
    $base = $ExecutionContext.SessionState.Path.CurrentFileSystemLocation.ProviderPath.TrimEnd('\')
    $check = {
        param($Bound, [bool]$Writes)
        $stop = {
            param($Why)
            [Console]::Error.WriteLine("Blocked: $Why. Scripts may only work with text and files inside the project folder.")
            [Threading.Thread]::Sleep(300)  # Lets output that is already on its way arrive
            [Environment]::Exit(77)
        }
        try {
            $resolver = $ExecutionContext.SessionState.Path
            $names = @($Bound['Name'], $Bound['NewName']) | Where-Object { $_ -is [string] }
            if ("$names" -match '[\\/:]' -or "$($Bound['Filter'])" -match '[\\/:]') { & $stop 'a name that contains a path' }
            if ("$($Bound['ItemType'])" -match 'link|junction') { & $stop 'creating links' }
            if ($Bound.ContainsKey('Stream')) { & $stop 'alternate data streams' }
            $given = foreach ($key in 'Path', 'LiteralPath', 'FilePath', 'Destination') {
                foreach ($path in @($Bound[$key])) { if ($null -ne $path) { [string]$path } }
            }
            foreach ($path in @($given)) {
                if ($path -match '^[\\/]{2}|::') { & $stop "$path is outside the project folder" }
                $provider = $drive = $null
                $full = $resolver.GetUnresolvedProviderPathFromPSPath($path, [ref]$provider, [ref]$drive)
                $targets = @($full)
                if ($provider.Name -eq 'FileSystem' -and $path -match '[*?\[]') {
                    $targets = @($full -replace '[*?]', '_')
                    try { $targets += @($resolver.GetResolvedProviderPathFromPSPath($path, [ref]$provider)) }
                    catch [System.Management.Automation.ItemNotFoundException] { }
                }
                foreach ($target in $targets) {
                    $target = [System.IO.Path]::GetFullPath($target).TrimEnd('\')
                    $within = $target -eq $base -or $target.StartsWith("$base\", [StringComparison]::OrdinalIgnoreCase)
                    if ($provider.Name -ne 'FileSystem' -or $target -notmatch '^..[^:]*$' -or -not $within) {
                        & $stop "$path is outside the project folder"
                    }
                    for ($at = $target; $at.Length -gt $base.Length; $at = [System.IO.Path]::GetDirectoryName($at)) {
                        if (([System.IO.File]::Exists($at) -or [System.IO.Directory]::Exists($at)) -and
                            ([System.IO.File]::GetAttributes($at) -band [System.IO.FileAttributes]::ReparsePoint)) {
                            & $stop "$path goes through a link"
                        }
                    }
                    if ($Writes) {
                        foreach ($name in @('') + $names) {
                            $relative = "$target\$name".Substring($base.Length).TrimEnd('\').Replace('\', '/')
                            if ($relative -match $ControlFiles) {
                                & $stop "changing $path, a build or tool file (use write_file or edit_file for it)"
                            }
                        }
                        if ($Bound['NewName'] -and "/$($Bound['NewName'])" -match $ControlFiles) { & $stop "renaming to a build or tool file" }
                    }
                }
            }
        }
        catch { & $stop "a path that cannot be checked ($($_.Exception.Message))" }
    }.GetNewClosure()
    Set-Item -Path function:Test-ProjectPath -Value $check -Options Constant, AllScope
    foreach ($name in $ReadCommands + $WriteCommands) {
        $command = Get-Command -Name $name -CommandType Cmdlet
        $body = [System.Management.Automation.ProxyCommand]::Create((New-Object System.Management.Automation.CommandMetadata $command))
        $guard = "Test-ProjectPath `$PSBoundParameters `$$($WriteCommands -contains $name)"
        # Windows PowerShell reads and writes the old ANSI code page unless told otherwise
        $encode = if ($name -match 'Content$|Csv$|^Select-String$|^Out-File$' -and $name -ne 'Clear-Content') {
            "if (-not `$PSBoundParameters.ContainsKey('Encoding')) { `$PSBoundParameters['Encoding'] = 'UTF8' }"
        }
        $guarded = $body -replace '(?m)^begin\s*\{', "begin`n{`n$($guard.Replace('$', '$$'))`n$("$encode".Replace('$', '$$'))"
        $guarded = $guarded -replace '(?m)^process\s*\{', "process`n{`n$($guard.Replace('$', '$$'))"
        if (([regex]::Matches($guarded, 'Test-ProjectPath')).Count -ne 2) { throw "$name could not be guarded" }
        Set-Item -Path "function:$name" -Value ([scriptblock]::Create($guarded)) -Options Constant, AllScope
    }
    Set-Variable -Name PSDefaultParameterValues -Value @{} -Scope Global -Option ReadOnly, AllScope -Force
    $ExecutionContext.SessionState.Applications.Clear()
    $ExecutionContext.SessionState.Scripts.Clear()
    $ExecutionContext.SessionState.LanguageMode = 'ConstrainedLanguage'
}).AddArgument($Root).AddArgument($ControlFiles).AddArgument($readCommands).AddArgument($writeCommands)
try { [void]$setup.Invoke() } catch { [void]$setup.Streams.Error.Add($_) }
if ($setup.Streams.Error.Count) {
    [Console]::Error.WriteLine("The script guard could not start: $($setup.Streams.Error[0])")
    exit 78
}

$run = [powershell]::Create()
$run.Runspace = $space
[void]$run.AddScript($code).AddCommand('Out-String').AddParameter('Stream', $true).AddParameter('Width', 400)
$nothing = New-Object 'System.Management.Automation.PSDataCollection[psobject]'
$nothing.Complete()
$lines = New-Object 'System.Management.Automation.PSDataCollection[psobject]'
$failed = $false
try {
    $running = $run.BeginInvoke($nothing, $lines)
    foreach ($line in $lines) { [Console]::Out.WriteLine("$line") }  # As it arrives, so a timeout keeps it
    [void]$run.EndInvoke($running)
}
catch {
    $failed = $true
    $cause = if ($_.Exception.InnerException) { $_.Exception.InnerException } else { $_.Exception }
    [Console]::Error.WriteLine($cause.Message)
}
foreach ($problem in $run.Streams.Error) {
    $failed = $true
    [Console]::Error.WriteLine("$problem (line $($problem.InvocationInfo.ScriptLineNumber))")
}
if ($failed -and "$($run.Streams.Error)$cause" -match 'core types') {
    [Console]::Error.WriteLine('Only basic types work here, not .NET classes such as [math] or [IO.File]. Use the file commands, or a Python script.')
}
exit [int]$failed
