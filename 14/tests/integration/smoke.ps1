param([string]$BaseUrl = "http://127.0.0.1:8080")

$ErrorActionPreference = 'Stop'
$root = Invoke-WebRequest -UseBasicParsing "$BaseUrl/"
if ($root.StatusCode -ne 200 -or $root.Content -notmatch 'Waybill Analyzer') {
    throw 'Nginx did not serve the frontend'
}
$assets = @([regex]::Matches($root.Content, '(?:src|href)="(/assets/[^"]+)"') | ForEach-Object {$_.Groups[1].Value})
if ($assets.Count -lt 2) { throw 'Frontend scripts and styles were not bundled' }
foreach ($asset in $assets) {
    if ((Invoke-WebRequest -UseBasicParsing "$BaseUrl$asset").StatusCode -ne 200) {
        throw "Frontend asset unavailable: $asset"
    }
}
foreach ($path in @('/upload','/documents','/documents/00000000-0000-0000-0000-000000000001/summary','/waybills/00000000-0000-0000-0000-000000000001','/analytics','/settings')) {
    if ((Invoke-WebRequest -UseBasicParsing "$BaseUrl$path").Content -ne $root.Content) {
        throw "SPA fallback unavailable: $path"
    }
}
$live = Invoke-RestMethod "$BaseUrl/api/health/live"
$ready = Invoke-RestMethod "$BaseUrl/api/health/ready"
if ($live.status -ne 'ok' -or $ready.status -ne 'ready' -or $ready.database -ne 'ok') {
    throw 'API or PostgreSQL did not pass health checks'
}

docker compose exec -T api alembic check
if ($LASTEXITCODE -ne 0) { throw 'Schema differs from SQLAlchemy metadata' }

$query = @'
BEGIN;
INSERT INTO document_jobs (id, document_path, result)
VALUES ('a440fda0-9303-4f4e-9fd5-d46ec207aa16', 'synthetic.pdf', '{"synthetic":true}');
DO $$
BEGIN
    IF NOT EXISTS (
        SELECT 1 FROM document_jobs
        WHERE id = 'a440fda0-9303-4f4e-9fd5-d46ec207aa16'
          AND status = 'pending' AND attempts = 0
          AND created_at IS NOT NULL AND updated_at IS NOT NULL
          AND result->>'synthetic' = 'true'
    ) THEN
        RAISE EXCEPTION 'Document job schema check failed';
    END IF;
END $$;
ROLLBACK;
'@
$query | docker compose exec -T db sh -c 'psql -X -v ON_ERROR_STOP=1 -U "$POSTGRES_USER" -d "$POSTGRES_DB"'
if ($LASTEXITCODE -ne 0) { throw 'PostgreSQL transaction smoke test failed' }

'Frontend, API, database connectivity, migration and document job schema passed.'
