"""Exercise the actual export requirements; no weights, sensor or remote model API."""
from importlib.metadata import version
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
