param(
    [Parameter(Mandatory=$true)][string]$ReportFolder,
    [Parameter(Mandatory=$true)][string]$PreviewFolder
)
$ErrorActionPreference = 'Stop'
$report = (Resolve-Path -LiteralPath $ReportFolder).Path
$null = New-Item -Force -ItemType Directory -Path $PreviewFolder
$preview = (Resolve-Path -LiteralPath $PreviewFolder).Path
$documentPath = (Get-ChildItem -LiteralPath $report -Filter '*.docx' -File).FullName
$deckPath = (Get-ChildItem -LiteralPath $report -Filter '*.pptx' -File).FullName
if (@($documentPath).Count -ne 1 -or @($deckPath).Count -ne 1) {
    throw 'Expected one formal manuscript and one presentation.'
}
$word = New-Object -ComObject KWPS.Application
$word.Visible = $false
$word.DisplayAlerts = 0
try {
    $doc = $word.Documents.Open($documentPath,$false,$false)
    foreach ($toc in $doc.TablesOfContents) { $toc.Update() }
    $null = $doc.Fields.Update()
    $doc.Repaginate()
    $doc.Save()
    $doc.ExportAsFixedFormat([IO.Path]::ChangeExtension($documentPath,'pdf'),17)
    $doc.Close(0)
} finally { $word.Quit() }

$presentation = New-Object -ComObject KWPP.Application
try {
    $deck = $presentation.Presentations.Open($deckPath,$true,$false,$false)
    $deck.SaveAs((Join-Path $preview 'defense.pdf'),32)
    $deck.Close()
} finally { $presentation.Quit() }
