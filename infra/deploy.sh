#!/usr/bin/env bash
# Upload web/ to sonify.rorads.com and invalidate the cache.
# No build step: web/ is served as-is (web/tests/ is excluded; the default CSV
# is a symlink into data/, which `aws s3 sync` follows).
# Usage: infra/deploy.sh
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
root=$(dirname "$here")
profile=${AWS_PROFILE_WRITE:-personal-admin}
bucket=$(terraform -chdir="$here" output -raw bucket)
dist=$(terraform -chdir="$here" output -raw distribution_id)
s3() { aws s3 "$@" --profile "$profile" --only-show-errors; }

s3 sync "$root/web/" "s3://$bucket/" --delete \
  --exclude '.*' --exclude '*/.*' --exclude 'tests/*' --exclude 'index.html' \
  --cache-control 'public, max-age=300'
s3 cp "$root/web/index.html" "s3://$bucket/index.html" --cache-control 'no-cache'
aws cloudfront create-invalidation --distribution-id "$dist" --paths '/*' \
  --profile "$profile" --query 'Invalidation.Id' --output text
echo "https://sonify.rorads.com/"
