# Confere se a máquina está pronta para integrar o site Cassyn com o classificador.
# Uso (na pasta site\dashboard):  npm run verificar
# Só lê: não instala, não apaga e não muda nada.
#
# Estrutura esperada:
#   sua-pasta\Classifica-o-de-Galaxias\   <- este repositório (o site fica em site\)
#   sua-pasta\modelos\checkpoints\       <- pacote dos modelos, fora do repositório
# Outra pasta de modelos:  npm run verificar -- -Modelos C:\astro-data
param([string]$Modelos = '')
$ErrorActionPreference = 'Continue'
$repo = (Resolve-Path (Join-Path $PSScriptRoot '..\..\..')).Path
$site = Join-Path $repo 'site'
$dash = Join-Path $site 'dashboard'
if (-not $Modelos) { $Modelos = Join-Path (Split-Path $repo -Parent) 'modelos' }
$checkpoints = Join-Path $Modelos 'checkpoints'
$script:erros = 0
$script:avisos = 0

function Ok($t) { Write-Host "[ok] $t" -ForegroundColor Green }
function Falha($t, $dica) {
  Write-Host "[x]  $t" -ForegroundColor Red
  if ($dica) { Write-Host "     $dica" -ForegroundColor Yellow }
  $script:erros++
}
function Aviso($t) { Write-Host "[!]  $t" -ForegroundColor Yellow; $script:avisos++ }
function Titulo($t) { Write-Host ''; Write-Host $t -ForegroundColor Cyan }

Write-Host 'Cassyn - verificação do ambiente de integração' -ForegroundColor Cyan
Write-Host "Repositório: $repo"
if ($repo -match 'OneDrive|Dropbox|Google Drive') {
  Aviso 'A pasta está dentro de uma nuvem (OneDrive/Dropbox). Prefira uma pasta fora da nuvem, como D:\cassyn'
}

Titulo '1. Pastas'
if ((Test-Path (Join-Path $repo '.git')) -and (Test-Path (Join-Path $repo 'src\astro_classifier'))) { Ok 'Git clone do repositório' }
else { Falha 'A pasta site não está dentro do git clone' 'A pasta site precisa ficar dentro da pasta do repositório.' }
if (Test-Path (Join-Path $dash 'package.json')) { Ok 'site\dashboard' } else { Falha 'site\dashboard não encontrado' }

Titulo '2. Node.js'
$node = Get-Command node -ErrorAction SilentlyContinue
if ($node) {
  $v = (& node --version).TrimStart('v')
  if ([version]$v -ge [version]'22.9.0') { Ok "Node $v" } else { Falha "Node $v é antigo" 'Instale o Node 22 LTS ou mais novo (nodejs.org).' }
} else { Falha 'Node.js não instalado' 'Instale o Node 22 LTS (nodejs.org).' }
if (Test-Path (Join-Path $dash 'node_modules')) { Ok 'Dependências do site instaladas' } else { Aviso 'Dependências do site faltando: rode "npm install" na pasta site\dashboard' }

Titulo '3. Python do classificador'
$pyRepo = Join-Path $repo '.venv\Scripts\python.exe'
if (Test-Path $pyRepo) {
  $v = (& $pyRepo -c "import sys; print('%d.%d.%d' % sys.version_info[:3])") 2>$null
  if ($v -and [version]$v -ge [version]'3.10.0') { Ok "Python $v (.venv)" } else { Falha "Python $v no .venv (precisa 3.10+)" }
  $libs = (& $pyRepo -c "import torch, torchvision, fastapi, uvicorn; print(torch.__version__, 'GPU' if torch.cuda.is_available() else 'CPU')") 2>$null
  if ($LASTEXITCODE -eq 0 -and $libs) { Ok "PyTorch e FastAPI instalados ($libs)" }
  else { Falha 'Faltam bibliotecas no .venv (torch, torchvision, fastapi ou uvicorn)' "Na pasta $repo rode: powershell -ExecutionPolicy Bypass -File scripts\setup_env.ps1" }
} else {
  $sys = Get-Command py -ErrorAction SilentlyContinue
  if (-not $sys) { $sys = Get-Command python -ErrorAction SilentlyContinue }
  if ($sys) { Aviso "Python encontrado ($($sys.Source)), mas o .venv do classificador ainda não existe" } else { Falha 'Python não instalado' 'Instale o Python 3.11 (python.org), marcando "Add to PATH".' }
  Falha 'Ambiente do classificador não criado' "Na pasta $repo rode: powershell -ExecutionPolicy Bypass -File scripts\setup_env.ps1"
}

Titulo '4. Pacote dos modelos'
Write-Host "     Pasta: $checkpoints"
foreach ($f in 'object_best.pt', 'galaxy_best.pt', 'nebula_best.pt', 'ood_threshold.json') {
  $p = Join-Path $checkpoints $f
  if (Test-Path $p) {
    $mb = [math]::Round((Get-Item $p).Length / 1MB, 1)
    Ok "$f ($mb MB)"
  } else { Falha "$f não encontrado" "Coloque o pacote em $checkpoints" }
}
$ood = Join-Path $checkpoints 'ood_threshold.json'
if (Test-Path $ood) {
  try { $null = Get-Content $ood -Raw | ConvertFrom-Json; Ok 'ood_threshold.json é um JSON válido' } catch { Falha 'ood_threshold.json está corrompido' }
}

Titulo '5. Portas'
foreach ($porta in 3001, 5173, 8000) {
  $uso = Get-NetTCPConnection -LocalPort $porta -State Listen -ErrorAction SilentlyContinue
  if (-not $uso) { Ok "Porta $porta livre"; continue }
  if ($porta -eq 8000) {
    try {
      $h = Invoke-RestMethod -Uri 'http://127.0.0.1:8000/health' -TimeoutSec 3
      Ok "Porta 8000 já é o classificador (modo $($h.mode), contrato $($h.contract_version))"
    } catch { Aviso 'Porta 8000 ocupada por outro programa' }
  } else { Aviso "Porta $porta ocupada (talvez o site já esteja rodando)" }
}

Write-Host ''
if ($script:erros -eq 0) {
  Write-Host "Pronto para integrar ($script:avisos aviso(s))." -ForegroundColor Green
  exit 0
}
Write-Host "Faltam $script:erros item(ns) e há $script:avisos aviso(s). Corrija os itens [x] acima." -ForegroundColor Red
exit 1
