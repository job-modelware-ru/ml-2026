$ErrorActionPreference = 'Stop'
Push-Location (Split-Path -Parent $PSScriptRoot)
try {
    if ((Get-Volume -DriveLetter C).SizeRemaining -lt 20GB) {
        throw 'C: disk reserve below 20 GiB'
    }

    $private = 'data/private'
    $output = 'data/experiments/demo'
    New-Item -ItemType Directory -Force $private, $output | Out-Null
    $token = "$private/demo-operator-token"
    $settings = "$private/demo.env"
    if (-not (Test-Path -LiteralPath $token)) {
        ([Guid]::NewGuid().ToString('N') + [Guid]::NewGuid().ToString('N')) |
            Set-Content -Encoding ascii -LiteralPath $token -NoNewline
    }
    if (-not (Test-Path -LiteralPath $settings)) {
        $password = [Guid]::NewGuid().ToString('N') + [Guid]::NewGuid().ToString('N')
        @(
            'POSTGRES_DB=waybill_demo',
            'POSTGRES_USER=waybill',
            "POSTGRES_PASSWORD=$password",
            'WAYBILL_PORT=8082',
            'WAYBILL_OPERATOR_ID=demo-operator',
            'WAYBILL_OPERATOR_TOKEN_PATH=./data/private/demo-operator-token',
            'WAYBILL_API_IMAGE=waybill-analyzer-api:stage13',
            'WAYBILL_WORKER_IMAGE=waybill-analyzer-htr:stage10',
            'WAYBILL_QUEUE_ENABLED=1'
        ) | Set-Content -Encoding ascii -LiteralPath $settings
    }

    $compose = @('compose', '-p', 'waybill-demo', '--env-file', $settings,
                 '-f', 'compose.yaml', '-f', 'deploy/demo/compose.demo.yaml')
    docker @compose config --quiet
    if ($LASTEXITCODE) { throw 'Invalid demonstration configuration' }
    $resolved = docker @compose config --format json | ConvertFrom-Json
    if ($LASTEXITCODE -or $resolved.name -ne 'waybill-demo' -or
        $resolved.services.db.environment.POSTGRES_DB -ne 'waybill_demo' -or
        $resolved.services.api.environment.POSTGRES_DB -ne 'waybill_demo' -or
        $resolved.services.worker.environment.POSTGRES_DB -ne 'waybill_demo' -or
        $resolved.services.nginx.ports[0].published -ne '8082' -or
        $resolved.services.nginx.ports[0].host_ip -ne '127.0.0.1' -or
        $resolved.volumes.documents.name -ne 'waybill-demo_documents' -or
        $resolved.volumes.postgres.name -ne 'waybill-demo_postgres') {
        throw 'Demonstration isolation check failed'
    }
    $productionDb = docker compose ps --status running -q db
    if ($LASTEXITCODE) { throw 'Could not check the existing application' }
    if ($productionDb) {
        $busy = docker compose exec -T db psql -U waybill -d waybill -Atc "select count(*) from document_jobs where status in ('pending','processing')"
        if ($LASTEXITCODE -or $busy -ne '0') { throw 'Wait for the existing application queue to become idle before GPU demonstration' }
    }

    docker @compose up -d --wait --wait-timeout 120 --no-build db api worker nginx
    if ($LASTEXITCODE) { throw 'Demonstration services did not become ready' }

    $integration = (Resolve-Path 'tests/integration').Path
    $tokenPath = (Resolve-Path $token).Path
    $outPath = (Resolve-Path $output).Path
    docker @compose run --rm --no-deps -T -e TEST_API=http://api:8000 -e PYTHONPATH=/app -v "${integration}:/integration:ro" -v "${tokenPath}:/run/test-token:ro" -v "${outPath}:/demo" --entrypoint python api /integration/demo_fixture.py
    if ($LASTEXITCODE) { throw 'Demonstration fixture check failed' }

    docker @compose ps
    if ($LASTEXITCODE) { throw 'Demonstration status unavailable' }
    Write-Output 'Demonstration: http://127.0.0.1:8082/'
    Write-Output 'Token file: data/private/demo-operator-token'
}
finally {
    Pop-Location
}
