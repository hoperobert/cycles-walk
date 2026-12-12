# Launch CYCLES WALK (Rust WASM + WebGPU 1:1 Blender 5.3.1 Cycles Path Tracer)
$root = Split-Path -Parent $MyInvocation.MyCommand.Path
Start-Process "http://127.0.0.1:8765/web/"
& powershell.exe -NoProfile -ExecutionPolicy Bypass -File "$root\serve.ps1" -Port 8765 -Root $root
