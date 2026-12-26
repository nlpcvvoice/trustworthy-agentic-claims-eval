# Protected Cloud Run MCP Deployment Checklist (`deploy/mcp`)

This container packages `claims_eval.mcp_server` using `MCP_TRANSPORT=sse` on port `8080` as a non-root user (`appuser`).

## Purpose

Cloud Run provides an optional managed HTTPS endpoint so remote clients can call the three MCP tools (`get_claim_details`, `calculate_payout`, `search_demo_policy`) without bundling database credentials locally. For offline CI and local development, `stdio` mode remains the default.

## Security & FinOps Rules

1. **No Anonymous Access**: Always deploy with `--no-allow-unauthenticated`. Callers must present a valid GCP IAM identity token (`Authorization: Bearer <ID_TOKEN>`).
2. **Secret Management**: Inject `SNOWFLAKE_*` credentials at runtime via GCP Secret Manager; never bake secrets into the Docker image.
3. **Scale-to-Zero Cost Cap**: Set `--min-instances=0` and `--max-instances=2` so idle spend stays near `$0` (daily budget cap `< $10/day`).
4. **Status Note**: This repository ships the container definition and deployment commands only. No live anonymous public execution endpoint is exposed.

## Deployment Commands (Run in GCP Cloud Shell)

```bash
PROJECT_ID="<YOUR_GCP_PROJECT_ID>"
REGION="us-central1"
SERVICE="claims-mcp-service"

gcloud run deploy "$SERVICE" \
  --source=. \
  --region="$REGION" \
  --project="$PROJECT_ID" \
  --no-allow-unauthenticated \
  --port=8080 \
  --min-instances=0 \
  --max-instances=2 \
  --memory=512Mi \
  --set-env-vars="MCP_TRANSPORT=sse,CLAIMS_DEFAULT_BACKEND=snowflake"
```

## Smoke Check (Authenticated)

```bash
SERVICE_URL=$(gcloud run services describe "$SERVICE" --region="$REGION" --format='value(status.url)')
TOKEN=$(gcloud auth print-identity-token)
curl -H "Authorization: Bearer $TOKEN" "$SERVICE_URL/sse"
```

## Clean Rollback / Teardown

```bash
# List revisions and route traffic back if needed
gcloud run revisions list --service="$SERVICE" --region="$REGION"

# Delete service when finished testing
gcloud run services delete "$SERVICE" --region="$REGION" --quiet
```
