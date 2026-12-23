# Downloads and extracts the MNIST dataset into the data/ folder (Windows PowerShell)
$ErrorActionPreference = "Stop"

$base = "https://storage.googleapis.com/cvdf-datasets/mnist"
$files = @(
    "train-images-idx3-ubyte",
    "train-labels-idx1-ubyte",
    "t10k-images-idx3-ubyte",
    "t10k-labels-idx1-ubyte"
)

$dir = $PSScriptRoot

foreach ($f in $files) {
    $gzPath  = Join-Path $dir "$f.gz"
    $outPath = Join-Path $dir $f

    Write-Host "Downloading $f.gz..."
    curl.exe -fsSL -o $gzPath "$base/$f.gz"

    Write-Host "Extracting $f..."
    $in  = [IO.File]::OpenRead($gzPath)
    $gz  = New-Object IO.Compression.GZipStream($in, [IO.Compression.CompressionMode]::Decompress)
    $out = [IO.File]::Create($outPath)
    $gz.CopyTo($out)
    $out.Close()
    $gz.Close()
    $in.Close()

    Remove-Item $gzPath
}

Write-Host "Done! MNIST files are ready in $dir"
