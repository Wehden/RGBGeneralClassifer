# Combined dependency candidate qualification

Base: main `5ebc75266e377bc1f0405b4f2273d19ce5e2571c`, whose exact-main
CI run `53024721725` passed. This branch combines the source changes from
#33, #36, #39, #41, #42, #43, #46 and #47 without merging any of those PRs.
The board retains Python 3.12; service-only Python 3.15 success does not
establish LiteRT support for a different board ABI.

#44's 0.29.2+cpu candidate remains blocked: no matching CPython 3.12 CPU wheel
was present in the official CPU index, and the old Torch 2.9.1 pin violates
its published torch>=2.14.0 dependency. This branch instead proposes the
published torch 2.14.0+cpu / torchvision 0.29.1+cpu pair for the isolated model
export environment. Registry wheel metadata was read, not inferred from a
green unrelated job. Training dependencies and deployed models are unchanged.

The required export job installs requirements-model-export.txt, runs pip check,
imports actual exporter libraries, executes native CPU NMS, and exports a tiny
random linear model through Torch ONNX and both ONNX Runtime/OpenVINO CPU
loaders. No pretrained weights are downloaded or model servers called. This
qualifies the package/export/load contract, not production model accuracy.

The native container jobs still use the reviewed Redis image in deploy/app.yaml
and exercise HTTP/auth, Lua deduplication, immutable evidence, outages, exports
and restart/persistence. The local runtime/browser jobs qualify synthetic
camera/API/SDK contracts; no attached camera is opened. Existing design IDs and
API selectors remain in ci/api-contracts.json; no spec approvals are invented.

The Alpine provisioner was previously outside candidate execution. Its source
Pod is privileged and targets host storage, so CI now pulls the actual candidate
image and invokes only `sh -n -c` on the manifest's script. The CI container is
nonroot, read-only, network-disabled and drops all capabilities; it has no host
mounts or namespaces. It prints resolved image identity and never executes
nsenter, exportfs or storage mutations. Unit coverage ensures those boundaries.
A green syntax check does not establish host-side provisioning behavior; that
requires a separately approved infrastructure operation.

Current-head CI checks provide the combined compatibility receipt. Any later
commit or base change needs readback before owner merge decisions. Individual
candidate greens are not substituted for the combined run. #44 remains a
separate unqualified candidate; this branch is a reviewable replacement, not
a silent change to its requested version. No merge, deploy, physical capture,
paid call or cluster workload is authorized or performed by this branch.
