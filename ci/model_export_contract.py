"""Exercise the actual export requirements; no weights, sensor or remote model API."""
from importlib.metadata import version
from pathlib import Path
import tempfile
import numpy as np
import torch
import torchvision
import ultralytics
import transformers
import openvino
import onnx
import onnxruntime
import onnxslim
import sentencepiece

boxes = torch.tensor([[0., 0., 1., 1.], [0., 0., 1., 1.]])
selected = torchvision.ops.nms(boxes, torch.tensor([.9, .8]), .5)
assert selected.tolist() == [0], selected
for package in ('torch', 'torchvision', 'ultralytics', 'transformers', 'openvino',
                'onnx', 'onnxruntime', 'onnxslim', 'sentencepiece'):
    print(package, version(package))
print('PASS actual CPU exporter imports and TorchVision native NMS operator')

# Exercise a real exporter and both production CPU loaders on tiny random weights.
# Training dependencies remain independently pinned; this is not a trainer upgrade.
torch.set_num_threads(2)
torch.manual_seed(7)
model = torch.nn.Linear(2, 2).eval()
inputs = torch.ones(1, 2)
expected = model(inputs).detach().numpy()
with tempfile.TemporaryDirectory(prefix='rgb-export-contract-') as directory:
    path = Path(directory) / 'tiny.onnx'
    torch.onnx.export(model, inputs, path, input_names=['pixels'], output_names=['embedding'],
                      dynamo=False, opset_version=17)
    onnx.checker.check_model(onnx.load(path))
    session = onnxruntime.InferenceSession(str(path), providers=['CPUExecutionProvider'])
    actual = session.run(None, {'pixels': inputs.numpy()})[0]
    np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=1e-5)
    core = openvino.Core()
    compiled = core.compile_model(core.read_model(str(path)), 'CPU', {'INFERENCE_PRECISION_HINT': 'f32'})
    result = compiled([inputs.numpy()])[compiled.output(0)]
    np.testing.assert_allclose(result, expected, rtol=1e-3, atol=1e-4)
print('PASS actual Torch ONNX export and ONNX Runtime / OpenVINO CPU load')
