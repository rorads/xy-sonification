# sonify.rorads.com

Private S3 bucket (`xy-sonification-prod-249085384162`) behind CloudFront
with OAC, ACM certificate in us-east-1, Route 53 alias in the `rorads.com`
zone. No CloudFront Function: `default_root_object` serves `/`, and the app's
pages are `#/...` fragments. Managed security-headers policy on responses.
Tagged `project=xy-sonification`, `environment=prod`.

    aws login --profile hub          # session for the personal-admin-tf profile
    terraform init && terraform apply

A push to `master` that changes `web/` deploys by itself
(`.github/workflows/deploy.yml`, role `xy-sonification-deploy`). By hand, if CI is
broken: `infra/deploy.sh` from the repo root. There is no build step.

`deploy.sh` syncs `web/` (minus `web/tests/`) to the bucket root, sets
`index.html` to `no-cache` and everything else to five minutes, then
invalidates `/*`.

State: `s3://pa-cloud-ops-tfstate-249085384162/xy-sonification/prod/terraform.tfstate`.
