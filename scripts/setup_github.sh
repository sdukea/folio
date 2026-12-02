#!/usr/bin/env bash
# One-time GitHub setup: labels, weekly milestones and branch protection for main.
# Needs the GitHub CLI logged in with admin rights on the repo (gh auth login).
set -euo pipefail
REPO=sdukea/folio

label() { gh label create "$1" --color "$2" --description "$3" --repo "$REPO" --force; }
label track-a     3152cc "Model & quantization"
label track-b     b2531c "Engine: scheduler & memory"
label track-c     0d7a64 "Serving & evaluation"
label integration 6f42c1 "Cross-track integration"
label bug         d73a4a "Something is broken"
label experiment  fbca04 "Benchmark or experiment run"
label docs        0075ca "Documentation"

for w in $(seq 1 10); do
  # Creating a milestone that already exists fails; that's fine when re-running.
  gh api "repos/$REPO/milestones" -f title="Week $w" >/dev/null 2>&1 || true
done

# main: changes only through PRs, 1 approval from a code owner, CI green and up to date.
gh api -X PUT "repos/$REPO/branches/main/protection" --input - <<'JSON'
{
  "required_status_checks": { "strict": true, "contexts": ["lint", "unit tests"] },
  "enforce_admins": false,
  "required_pull_request_reviews": {
    "required_approving_review_count": 1,
    "require_code_owner_reviews": true
  },
  "restrictions": null,
  "required_linear_history": true,
  "allow_force_pushes": false
}
JSON
echo "GitHub setup done for $REPO"
