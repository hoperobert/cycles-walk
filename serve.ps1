param([int]$Port = 8765, [string]$Root = "C:\Users\robho\cycles_walk")

$listener = New-Object System.Net.HttpListener
$listener.Prefixes.Add("http://127.0.0.1:$Port/")
$listener.Start()
Write-Host "Cycles Walk HTTP server listening on http://127.0.0.1:$Port/web/"

$mimeTypes = @{
    ".html"  = "text/html; charset=utf-8"
    ".js"    = "application/javascript; charset=utf-8"
    ".css"   = "text/css; charset=utf-8"
    ".wasm"  = "application/wasm"
    ".wgsl"  = "text/plain; charset=utf-8"
    ".cube"  = "text/plain; charset=utf-8"
    ".spi1d" = "text/plain; charset=utf-8"
    ".png"   = "image/png"
    ".jpg"   = "image/jpeg"
    ".svg"   = "image/svg+xml"
}

try {
    while ($listener.IsListening) {
        $ctx = $listener.GetContext()
        $req = $ctx.Request
        $res = $ctx.Response
        try {
            $rel = [Uri]::UnescapeDataString($req.Url.AbsolutePath.TrimStart('/'))
            if ([string]::IsNullOrEmpty($rel) -or $rel -eq "web" -or $rel -eq "web/") {
                $rel = "web/index.html"
            }
            $full = [IO.Path]::GetFullPath((Join-Path $Root $rel))
            if (-not $full.StartsWith([IO.Path]::GetFullPath($Root), [StringComparison]::OrdinalIgnoreCase) -or -not (Test-Path $full -PathType Leaf)) {
                $res.StatusCode = 404
                $res.Close()
                continue
            }
            $ext = [IO.Path]::GetExtension($full).ToLowerInvariant()
            $res.ContentType = if ($mimeTypes.ContainsKey($ext)) { $mimeTypes[$ext] } else { "application/octet-stream" }
            $res.Headers.Add("Cache-Control", "no-store")
            $bytes = [IO.File]::ReadAllBytes($full)
            $res.ContentLength64 = $bytes.Length
            $res.OutputStream.Write($bytes, 0, $bytes.Length)
            $res.Close()
        } catch {
            try { $res.StatusCode = 500; $res.Close() } catch {}
        }
    }
} finally {
    $listener.Stop()
}
