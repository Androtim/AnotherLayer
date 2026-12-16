#!/usr/bin/env python3
"""Generate AnotherLayer presentation-style PDFs via headless Microsoft Edge.

Outputs:
  - docs/ENGINEERING_NOTEBOOK.pdf (12 pages, < 1.0 MB)
  - docs/MILESTONE_SUMMARY.pdf (3 pages, < 1.0 MB)

Optionally renders every PDF page to PNG previews using Windows.Data.Pdf.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ONE_MB_BYTES = 1_048_576


def find_msedge() -> Path:
    candidates = [
        Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
        Path(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"),
    ]
    which_edge = shutil.which("msedge") or shutil.which("msedge.exe")
    if which_edge:
        candidates.insert(0, Path(which_edge))
    for path in candidates:
        if path.is_file():
            return path
    raise FileNotFoundError("Microsoft Edge (msedge.exe) not found.")


def render_pdf(edge_exe: Path, html_path: Path, pdf_path: Path) -> int:
    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="al_edge_pdf_") as user_data_dir:
        file_url = html_path.resolve().as_uri()
        cmd = [
            str(edge_exe),
            "--headless=new",
            "--disable-gpu",
            "--no-first-run",
            "--no-default-browser-check",
            "--disable-extensions",
            "--no-pdf-header-footer",
            f"--user-data-dir={user_data_dir}",
            f"--print-to-pdf={pdf_path.resolve()}",
            file_url,
        ]
        result = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if result.returncode != 0 or not pdf_path.is_file():
            raise RuntimeError(
                f"Edge PDF export failed for {html_path.name} (code {result.returncode}):\n"
                f"{result.stderr}"
            )
    size = pdf_path.stat().st_size
    if size >= ONE_MB_BYTES:
        raise RuntimeError(
            f"Generated PDF {pdf_path} is {size:,} bytes (>= 1.0 MB limit)."
        )
    return size


def render_pdf_pages_to_png(pdf_path: Path, out_dir: Path, prefix: str, width: int = 1600, height: int = 900) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    ps_script = f"""
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Runtime.WindowsRuntime
$null = [Windows.Data.Pdf.PdfDocument, Windows.Data.Pdf, ContentType=WindowsRuntime]
$null = [Windows.Storage.StorageFile, Windows.Storage, ContentType=WindowsRuntime]
$null = [Windows.Storage.Streams.InMemoryRandomAccessStream, Windows.Storage.Streams, ContentType=WindowsRuntime]

$asTaskGeneric = ([System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object {{
    $_.Name -eq 'AsTask' -and $_.GetParameters().Count -eq 1 -and $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperation`1'
}})[0]
function Await($op, $type) {{
    $m = $asTaskGeneric.MakeGenericMethod($type)
    $t = $m.Invoke($null, @($op))
    $t.Wait()
    return $t.Result
}}
$asTaskAction = ([System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object {{
    $_.Name -eq 'AsTask' -and $_.GetParameters().Count -eq 1 -and $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncAction'
}})[0]
function AwaitAction($op) {{
    $t = $asTaskAction.Invoke($null, @($op))
    $t.Wait()
}}

$pdfFile = Await ([Windows.Storage.StorageFile]::GetFileFromPathAsync('{pdf_path.resolve()}')) ([Windows.Storage.StorageFile])
$doc = Await ([Windows.Data.Pdf.PdfDocument]::LoadFromFileAsync($pdfFile)) ([Windows.Data.Pdf.PdfDocument])
$count = $doc.PageCount
Write-Output "PAGE_COUNT=$count"

for ($i = 0; $i -lt $count; $i++) {{
    $page = $doc.GetPage([uint32]$i)
    $outName = "{prefix}_page_" + ($i + 1).ToString("D2") + ".png"
    $outPath = Join-Path '{out_dir.resolve()}' $outName
    $stream = New-Object Windows.Storage.Streams.InMemoryRandomAccessStream
    $opts = New-Object Windows.Data.Pdf.PdfPageRenderOptions
    $opts.DestinationWidth = {width}
    $opts.DestinationHeight = {height}
    AwaitAction ($page.RenderToStreamAsync($stream, $opts))
    $reader = New-Object Windows.Storage.Streams.DataReader($stream.GetInputStreamAt(0))
    $size = [uint32]$stream.Size
    $null = Await ($reader.LoadAsync($size)) ([uint32])
    $bytes = New-Object byte[] $size
    $reader.ReadBytes($bytes)
    [System.IO.File]::WriteAllBytes($outPath, $bytes)
    $reader.Dispose()
    $stream.Dispose()
    $page.Dispose()
    Write-Output "RENDERED=$outPath"
}}
"""
    res = subprocess.run(
        ["powershell", "-NoProfile", "-Command", ps_script],
        capture_output=True,
        text=True,
        check=False,
    )
    if res.returncode != 0:
        raise RuntimeError(f"WinRT PDF-to-PNG render failed:\n{res.stderr}\n{res.stdout}")
    rendered: list[Path] = []
    for line in res.stdout.splitlines():
        if line.startswith("RENDERED="):
            rendered.append(Path(line.split("=", 1)[1].strip()))
    return rendered


def main() -> int:
    parser = argparse.ArgumentParser(description="Build AnotherLayer Engineering Handbook & Milestone Summary PDFs.")
    parser.add_argument(
        "--preview-dir",
        action="append",
        default=[],
        help="Optional directory to render PNG previews of every PDF page.",
    )
    args = parser.parse_args()

    notebook_dir = Path(__file__).resolve().parent
    repo_root = notebook_dir.parent.parent

    handbook_html = notebook_dir / "handbook.html"
    milestone_html = notebook_dir / "milestone_summary.html"

    docs_notebook_pdf = repo_root / "docs" / "ENGINEERING_NOTEBOOK.pdf"
    milestone_pdf = repo_root / "docs" / "MILESTONE_SUMMARY.pdf"

    edge_exe = find_msedge()
    print(f"Using Edge: {edge_exe}")

    handbook_size = render_pdf(edge_exe, handbook_html, docs_notebook_pdf)
    milestone_size = render_pdf(edge_exe, milestone_html, milestone_pdf)

    print(f"Built {docs_notebook_pdf}: {handbook_size:,} bytes ({handbook_size / 1024:.1f} KiB)")
    print(f"Built {milestone_pdf}: {milestone_size:,} bytes ({milestone_size / 1024:.1f} KiB)")

    for raw_dir in args.preview_dir:
        preview_dir = Path(raw_dir)
        hb_pngs = render_pdf_pages_to_png(docs_notebook_pdf, preview_dir, "handbook")
        ms_pngs = render_pdf_pages_to_png(milestone_pdf, preview_dir, "milestone")
        print(f"Rendered {len(hb_pngs)} handbook PNGs and {len(ms_pngs)} milestone PNGs into {preview_dir}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
