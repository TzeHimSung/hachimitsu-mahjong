# Build paper/main.tex into paper/main.pdf using tectonic or pdflatex + bibtex
$ErrorActionPreference = "Stop"
Push-Location $PSScriptRoot
try {
    if (Get-Command tectonic -ErrorAction SilentlyContinue) {
        tectonic main.tex
        if ($LASTEXITCODE -ne 0) { throw "tectonic build failed" }
        Write-Host "Successfully built paper/main.pdf via tectonic"
        return
    }
    foreach ($tool in @("pdflatex", "bibtex")) {
        if (-not (Get-Command $tool -ErrorAction SilentlyContinue)) {
            throw "Required TeX tool '$tool' (or 'tectonic') not found in PATH."
        }
    }
    pdflatex -interaction=nonstopmode main.tex
    if ($LASTEXITCODE -ne 0) { throw "pdflatex pass 1 failed" }
    bibtex main
    if ($LASTEXITCODE -ne 0) { throw "bibtex failed" }
    pdflatex -interaction=nonstopmode main.tex
    if ($LASTEXITCODE -ne 0) { throw "pdflatex pass 2 failed" }
    pdflatex -interaction=nonstopmode main.tex
    if ($LASTEXITCODE -ne 0) { throw "pdflatex pass 3 failed" }
    Write-Host "Successfully built paper/main.pdf via pdflatex"
} finally {
    Pop-Location
}
