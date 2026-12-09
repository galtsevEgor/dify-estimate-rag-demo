$ErrorActionPreference = 'Stop'

$project = 'dify-estimate-demo'
$difyVersion = '1.20.0'
$runtime = Join-Path $env:LOCALAPPDATA "Temp/$project-$difyVersion"
$composeDirectory = Join-Path $runtime 'docker'
$ollamaContainer = "$project-ollama"

function Invoke-Docker {
    & docker @args
    if ($LASTEXITCODE -ne 0) { throw "Docker завершился с кодом $LASTEXITCODE." }
}

Invoke-Docker version --format '{{.Server.Version}}'
if (-not (Test-Path -LiteralPath "$runtime/.git")) {
    & git clone --depth 1 --filter=blob:none --sparse --branch $difyVersion https://github.com/langgenius/dify.git $runtime
    if ($LASTEXITCODE -ne 0) { throw 'Не удалось скачать Dify.' }
}
& git -C $runtime sparse-checkout add docker
if ($LASTEXITCODE -ne 0) { throw 'Не удалось получить Compose-файлы Dify.' }

$envPath = Join-Path $composeDirectory '.env'
if (-not (Test-Path -LiteralPath $envPath)) {
    $defaults = [IO.File]::ReadAllText((Join-Path $composeDirectory '.env.example'))
    $defaults = $defaults -replace '(?m)^COMPOSE_PROFILES=.*\r?$', 'COMPOSE_PROFILES=qdrant,postgresql,collaboration'
    $settings = @(
        'VECTOR_STORE=qdrant'
        'EXPOSE_NGINX_PORT=127.0.0.1:18080'
        'EXPOSE_NGINX_SSL_PORT=127.0.0.1:18443'
        'EXPOSE_PLUGIN_DEBUGGING_PORT=15003'
        ('SECRET_KEY=' + [guid]::NewGuid().ToString('N') + [guid]::NewGuid().ToString('N'))
    )
    [IO.File]::WriteAllText($envPath, $defaults.TrimEnd() + "`n" + ($settings -join "`n") + "`n")
}

$overridePath = Join-Path $composeDirectory 'docker-compose.override.yaml'
if (-not (Test-Path -LiteralPath $overridePath)) {
    [IO.File]::WriteAllText($overridePath, "services:`n  plugin_daemon:`n    ports: !reset []`n")
}

Push-Location -LiteralPath $composeDirectory
try {
    Invoke-Docker compose -p $project up -d --quiet-pull
} finally {
    Pop-Location
}

$existingContainer = Invoke-Docker ps -a --filter "name=^/$ollamaContainer$" --format '{{.Names}}'
if ($existingContainer -eq $ollamaContainer) {
    Invoke-Docker start $ollamaContainer
} else {
    Invoke-Docker run -d --name $ollamaContainer --network "${project}_default" `
        --mount "type=volume,source=$project-models,target=/root/.ollama" ollama/ollama:0.11.11
}
$models = Invoke-Docker exec $ollamaContainer ollama list
if (-not ($models -match '^bge-m3:latest\s')) {
    Invoke-Docker exec $ollamaContainer ollama pull 'bge-m3'
}
if (-not ($models -match '^qwen2\.5:1\.5b\s')) {
    Invoke-Docker exec $ollamaContainer ollama pull 'qwen2.5:1.5b'
}

$ready = $false
for ($attempt = 0; $attempt -lt 75; $attempt++) {
    try {
        $status = Invoke-RestMethod -Uri 'http://127.0.0.1:18080/console/api/setup' -TimeoutSec 3
        $ready = $status.step -in 'not_started', 'finished'
        if ($ready) { break }
    } catch {
        Start-Sleep -Seconds 2
    }
}
if (-not $ready) { throw 'Dify API did not become ready. Check the Compose API logs.' }
Write-Host 'Dify: http://127.0.0.1:18080'
