# Dependency inventory and API traceability

Baseline: current main `e4ee271a7288562e166af69a4f0f2a92b4cfdd5a`.
This change prepares version-update configuration and bounded offline API tests.
It does not approve dependency bumps, enable auto-merge, deploy, change security
settings, or run a cluster/GPU/cloud-model workload.

## Manifest inventory

| Ecosystem / configured directory | Actual inputs |
| --- | --- |
| `github-actions` `/` (existing) | `.github/workflows/ci.yml`, immutable action SHAs with release comments |
| `npm` `/` (existing) | `package.json`, `package-lock.json`, Playwright dev dependency |
| `pip` `/` | `requirements.txt`, `requirements-dev.txt`, `requirements-test.txt`, `requirements-local.txt`, `requirements-desktop.txt`, `requirements-artifacts.txt`, `requirements-model-export.txt`, `requirements-training-ci.txt` |
| `pip` `/board` | `requirements.txt`, new `requirements-yoloe.txt` |
| `pip` `/training/materials` | new `requirements.txt`, preserving the GPU trainer's six inline package pins |
| `docker` `/` | `Dockerfile`: pinned Python base |
| `docker` `/board` | `Dockerfile`: pinned Python base; `Dockerfile.yoloe`: local build ARG base |
| `docker` `/training/materials` | `Dockerfile`: pinned PyTorch/CUDA base |
| `docker` `/deploy` | `app.yaml`: pinned Redis Deployment; `storage-provision-home.yaml`: Alpine provisioner Pod |

The board's inline ONNX Runtime pin and trainer's inline pip pins were moved
unchanged into real requirements files consumed by their Dockerfiles. The
trainer retains its existing `training/materials` build context. This gives pip
an update surface without changing the package versions or doing a GPU build.
Each ecosystem retains the existing weekly schedule and a limit of three open
version-update PRs per entry. No automatic merging is added.

### Recognition evidence and limits

The [GitHub ecosystem reference](https://docs.github.com/en/code-security/reference/supply-chain-security/supported-ecosystems-and-repositories)
explicitly supports pip, Actions, npm, Docker and Docker image tags in Kubernetes
manifests. The Dependabot-core source inspected at
`fab0c91f964bc7da6005aaefc9d69c2f670efc07` uses filename/content matching for
Python `.txt` inputs, accepts files named `requirements*`, and scans Dockerfile /
Containerfile names plus YAML inputs for Docker. Source references:
[Python fetcher](https://github.com/dependabot/dependabot-core/blob/fab0c91f964bc7da6005aaefc9d69c2f670efc07/python/lib/dependabot/python/shared_file_fetcher.rb),
[Docker fetcher](https://github.com/dependabot/dependabot-core/blob/fab0c91f964bc7da6005aaefc9d69c2f670efc07/docker/lib/dependabot/docker/file_fetcher.rb).

`tests/test_dependency_coverage.py` parses the actual configuration and fails
if any repository requirements/Dockerfile directory lacks an entry. It checks
CI's PR/main triggers and that the aggregate `test` depends on every lane.
This is local manifest-recognition/configuration evidence, not a claim that
GitHub has run the newly proposed update jobs. After an approved default-branch
merge, the repository owner must inspect Dependabot update logs for all three
pip directories and four Docker directories, including discovered files and
registry errors. The authenticated dependency-graph SBOM API returned 404 in
this audit, so it cannot establish recognition. No update-job success is claimed.

### Explicit exceptions

- Compose has no remotely resolvable third-party image: `deploy/board-compose.yaml`
  takes an operator-supplied `BOARD_IMAGE`; the Uno Q brick pins a locally built
  `rgb-classifier` release. Likewise the YOLOE Dockerfile's `BASE_IMAGE` and
  Kubernetes `RGB_IMAGE` placeholders are application release artifacts.
  Dependabot cannot infer or publish replacements for these local/operator inputs.
  Preserve release/rollback gates; no empty Compose job or registry secret is added.
- CI matrix Python container pins are workflow data, not Action `uses` entries
  or Kubernetes image manifests. Actions updates do not prove these pins are
  updated. They require a reviewed manual pin refresh and normal CI; this gap
  is recorded rather than claiming Docker scans workflow matrix data.
- Base-image OS packages are not separate repository package-manager manifests;
  their updates come through base-image reviews. No apt updater is invented.
- Model weights, calibration/artifact manifests and SHA receipts are not package
  dependencies; preserve their provenance and model qualification process.
- Hardware/SDK wheel constraints and the PyTorch CPU index can make a proposed
  bump unresolvable. Let the job report that failure; do not silently relax pins,
  load models, or change registries. Inline one-off script installer pins still
  need review against the managed export requirements.

## Existing requirements to actual API checks

There is no `spec/` directory in current main. The existing numbered contract is
`docs/local-femto-bedrock-design.md`; its text explicitly distinguishes proposed
requirements from acceptance evidence. `docs/design.md` contains the protected
board/archive contract without requirement IDs. This change does not invent
System2 approvals or new IDs. Formal spec migration/approval belongs to the owner.

Machine-readable selectors: `ci/api-contracts.json`. The validator verifies each
ID exists in that design and every selector exists in the test source. All
mapped tests run in the existing `unit` job on Python 3.12/3.13, with JUnit and
statement/branch coverage artifacts and the required aggregate `test`.

| Existing requirement | API use case / actual test coverage |
| --- | --- |
| API-01, API-04, API-05 | Unauthenticated frame bundle/raw-depth/IR GETs, immutable identity headers, safe NPZ decoding and exact uint16 round trips (`test_frame_bundle_raw_planes_calibration_and_headers`) |
| API-02 | Partial: CLI/settings defaults and persistence (`test_settings_concurrency_restart_and_cli_defaults`); production listener bind/status coupling is not newly proven by this run |
| API-03 | Pinned detections return 202 while that frame has no result; latest completed frame stays identified (`test_frame_eviction_and_pinned_detections_pending`) |
| API-06 | New parameterized GETs for frame, calibration, color snapshot, depth raw and detections distinguish malformed UUID 400 and missing/evicted UUID 410; existing stale-frame health/archive test covers unavailability |
| API-07 | Existing eight-slot admission/release test through the registered view; real concurrent HTTP sockets belong to browser/container qualification |
| API-08 | New successful read and rejected-capture HTTP cases leave observations/jobs/attempts unchanged; existing explicit capture stores one stable snapshot and exports checksum-matching assets |
| DATA-02 | Actual archive replay/conflict paths preserve initial data (`test_archive_idempotence_conflicts_and_exact_assets`) |
| DATA-07 | Stale evaluations and snapshot exports (`test_stale_evaluation_and_local_review_export_snapshot`) |
| VLM-04 | Invalid/truncated model response cases cannot publish a label; transport is mocked, no cloud calls |
| VLM-07 | Pause/manual fallback pins model choices (`test_pause_and_manual_fallback_pin`) |
| Protected archive, `docs/design.md` | Actual ingest missing-token 401, source-token denial, ingest-role history/image/live 404, UUID replay and archive read success in the mapped web/portable tests |

No end-to-end Cloudflare/LaminarAuth approval or denial flow, physical camera,
production archive, destructive failure drill, accuracy or live model capacity
is established here. Those remain separate acceptance work, not green API claims.

## Current PR/CI receipts and execution boundary

- PR #33: `c4b43d7c0b03cd754718db39257d84da6b5c5b35`, all ten checks green;
  [run 47734651633](https://github.com/Wehden/RGBGeneralClassifer/actions/runs/47734651633).
- PR #36: `60693e82037e306e6534dc71d886fff090cd2956`, all ten checks green;
  [run 50713260352](https://github.com/Wehden/RGBGeneralClassifer/actions/runs/50713260352).
- Neither bump is merged by this change. PR #29 owns selected-camera status;
  this change does not touch its UI file. The original checkout's dirty
  `deploy/storage-home.yaml` is preserved.
- Bounded local run: 29 passing test instances from all mapped selectors plus
  dependency/configuration validation, CPython 3.14; JUnit receipt retained at
  `/tmp/rgb-dependency-evidence/api-contracts.xml`. This does not substitute for
  new-head Python 3.12/3.13 CI or native image build receipts.
- No new image was built or pulled, so there is no disposable Docker image to
  retire. The requirements extraction still needs normal image qualification.
  The initial preparation stopped before pushing because a PR triggers all
  hosted runtime/container/training lanes. The owner subsequently authorized
  pushing this branch and running that existing CI matrix. Current-head results
  are recorded in the PR checks; this document does not predeclare their outcome.
  Dependabot update-job execution still requires the configuration to reach the
  default branch and remains separate from CI.
