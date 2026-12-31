# Dependency candidate qualification

The previous green matrix did not establish every proposed dependency change.
The Redis smoke harness pinned a different image and the model-export requirements
were not installed by any job. The harness now reads the immutable Redis image
from the candidate's `deploy/app.yaml`, and the required `model-export` lane
installs the actual exporter requirements, runs `pip check`, imports its tools
and executes TorchVision's native CPU NMS operator. It loads no model weights
and calls no remote model API. These checks join the existing requirement/API
map in `ci/api-contracts.json`; physical capture and externally managed access
acceptance remain separate.

## Current triage evidence

| PR | Candidate / evidence | Decision before additional checks |
| --- | --- | --- |
| #33 | setup-node head `c4b43d7`, ten hosted checks pass, behind main | Refresh base/checks before treating as current-main qualified |
| #36 | Playwright head `60693e8`, ten hosted checks pass, behind main | Refresh base/checks before treating as current-main qualified |
| #39 | service Python 3.15 head `8229928`, real candidate service image builds and passes isolated Redis/API/restart checks on both architectures | Runtime-qualified; no board compatibility claim |
| #40 | board Python 3.15 head `1750066`, run `52636860543` fails on both architectures: no `ai-edge-litert==2.1.6` distribution | Blocked; preserve qualified 3.12 board ABI. A new interpreter requires actual LiteRT/ONNX/camera qualification, not relaxed pins |
| #41 | Redis 8.12.2 head `2cfb9cd`, prior green smoke used Redis 7.4.9, not candidate nor deployed 7.4.6 | Hold until candidate-manifest harness passes actual 8.12.2 startup/Lua/restart/API checks |
| #42 | boto3 head `d5b7b95`, installed local-runtime requirements pass real botocore request/response qualification with stubbed transport | Runtime-qualified; no real Bedrock/cloud request or spend |
| #43 | pypylon head `49c22b1`, candidate local requirements install on both architectures; SDK import and camera-adapter contract doubles pass | Runtime-qualified; physical Basler capture remains untested and is not authorized here |
| #44 | torchvision head `8957e34`, exporter keeps torch 2.9.1+cpu; PyPI metadata for 0.29.2 requires torch>=2.14.0. CPU index also returned no matching 0.29.2 cp312 x86_64 wheel during this audit | Blocked despite unrelated green jobs; qualify a coordinated torch/torchvision pair in actual exporter environment |

Metadata source: `https://pypi.org/pypi/torchvision/0.29.2/json` (HTTP200,
`Requires-Dist: torch>=2.14.0`), compared to the checked-in torch pin. The
original board failure logs are retained in the GitHub run above. Current PR
heads, mergeability and CI must be rechecked before any owner merge decision.
These rows describe individual candidates, not an untested combined batch.
No merge, deploy, live change, model load or physical camera access is implied.

The board-specific Dependabot entry permits qualified 3.12 patch/digest updates
and ignores Python>=3.13 until an explicit interpreter/SDK upgrade is qualified.
This does not block service-image interpreter proposals or package security fixes.

Daily owner triage should recheck changed heads and failed logs, compare actual
installed candidate dependencies/images with each job, preserve operator work,
and stay quiet on unchanged non-actionable state. The organization coordinator
owns dispatch; this change does not create a second overlapping daily schedule.
