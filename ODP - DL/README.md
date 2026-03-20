# Smart Dump Monitoring & Optimal Dump Packing (ODP)

A deep-learning system that monitors dump truck operations on a GPS-defined grid, classifies cell fill states via a MobileNetV2 vision model, and coordinates multiple trucks with collision avoidance, connectivity-safe sequencing, and a live Flask dashboard.

---

## Project Overview

| Component | Description |
|---|---|
| `odp/data/` | Synthetic dataset generator (EMPTY / FILLED classes) |
| `odp/training/` | MobileNetV2 / EfficientNet-B0 trainer and evaluator |
| `odp/inference/` | Real-time inference engine with recapture signalling |
| `odp/grid/` | GPS→cell mapper (pyproj + Shapely) and thread-safe state manager |
| `odp/planning/` | A* path planner, fill sequencer, connectivity checker |
| `odp/fleet/` | Fleet manager (assignment, proximity, deadlock) and truck controller |
| `odp/metrics/` | Packing efficiency, elapsed time, collision/reassignment counters |
| `odp/deployment/` | ONNX and TFLite export with round-trip validation |
| `odp/dashboard/` | Flask dashboard with live grid, metrics, and truck overlays |
| `main.py` | System entry point — wires all components and starts the dashboard |

---

## Installation

Requires Python 3.10+.

```bash
pip install -r requirements.txt
```

For ONNX export support (required by the exporter):

```bash
pip install onnxscript
```

---

## Dataset Generation

```bash
python -c "
from odp.data.dataset_generator import generate_dataset
generate_dataset('dataset', num_images_per_class=500, split_ratio=(0.7, 0.15, 0.15))
"
```

Images are written to `dataset/{train,val,test}/{empty,filled}/`.

---

## Training

```bash
python -c "
from odp.training.trainer import train
result = train('dataset', model_name='mobilenetv2', epochs=15, patience=3, checkpoint_path='checkpoints/best_model.pt')
print('Best val accuracy:', result.best_val_accuracy)
"
```

The best checkpoint is saved to `checkpoints/best_model.pt` whenever validation accuracy improves.

---

## Evaluation

```bash
python -c "
from odp.training.evaluator import evaluate
result = evaluate('checkpoints/best_model.pt', 'dataset/test', 'results')
print(result)
"
```

Outputs:
- `results/confusion_matrix.png`
- `results/accuracy_loss.png`
- `results/classification_report.json`

---

## Inference

```python
from odp.inference.engine import InferenceEngine

engine = InferenceEngine('checkpoints/best_model.pt', confidence_threshold=0.80)
result = engine.predict('path/to/image.jpg')
print(result.label, result.confidence, result.needs_recapture)
```

Or using the module-level convenience function:

```python
from odp.inference.engine import predict_image
print(predict_image('path/to/image.jpg'))
# {'class': 'EMPTY', 'confidence': 0.94}
```

---

## Dashboard

Edit `config.yaml` to set your GPS polygon, number of trucks, and other parameters, then:

```bash
python main.py
```

Open `http://localhost:5000` in a browser. The grid updates every second (configurable via `dashboard_refresh_interval` in `config.yaml`).

---

## Export

### ONNX

```python
from odp.deployment.exporter import export_onnx
export_onnx('checkpoints/best_model.pt', 'exported_models/model.onnx')
```

### TFLite

```python
from odp.deployment.exporter import export_tflite
export_tflite('checkpoints/best_model.pt', 'exported_models/model.tflite')
```

### Validate round-trip

```python
from odp.deployment.exporter import validate_export
ok = validate_export('checkpoints/best_model.pt', 'exported_models/model.onnx', image_paths)
print('Predictions match:', ok)
```

---

## Running Tests

```bash
python -m pytest tests/ -v
```

Uses Hypothesis with `max_examples=20` for fast CI runs. Increase in `tests/conftest.py` for thorough validation.

---

## Deployment on Edge Devices

### Raspberry Pi (TFLite)

1. Install dependencies on the Pi:
   ```bash
   pip install tflite-runtime numpy Pillow
   ```
2. Copy `exported_models/model.tflite` to the Pi.
3. Run inference:
   ```python
   import tflite_runtime.interpreter as tflite
   import numpy as np
   from PIL import Image

   interpreter = tflite.Interpreter(model_path='model.tflite')
   interpreter.allocate_tensors()
   inp = interpreter.get_input_details()[0]
   out = interpreter.get_output_details()[0]

   img = Image.open('image.jpg').convert('RGB').resize((224, 224))
   tensor = np.array(img, dtype=np.float32)[None] / 255.0
   interpreter.set_tensor(inp['index'], tensor)
   interpreter.invoke()
   logits = interpreter.get_tensor(out['index'])
   label = ['EMPTY', 'FILLED'][int(np.argmax(logits))]
   ```

### NVIDIA Jetson Nano (ONNX via onnxruntime-gpu)

1. Install ONNX Runtime with GPU support:
   ```bash
   pip install onnxruntime-gpu
   ```
2. Copy `exported_models/model.onnx` to the Jetson.
3. Run inference:
   ```python
   import onnxruntime as ort
   import numpy as np
   from PIL import Image

   session = ort.InferenceSession('model.onnx', providers=['CUDAExecutionProvider'])
   img = Image.open('image.jpg').convert('RGB').resize((224, 224))
   tensor = np.array(img, dtype=np.float32)[None] / 255.0
   # Transpose to NCHW
   tensor = tensor.transpose(0, 3, 1, 2)
   logits = session.run(None, {'input': tensor})[0]
   label = ['EMPTY', 'FILLED'][int(np.argmax(logits))]
   ```

---

## Configuration (`config.yaml`)

| Key | Default | Description |
|---|---|---|
| `confidence_threshold` | `0.80` | Minimum confidence to accept a prediction |
| `safe_distance` | `2` | Minimum cell distance between trucks |
| `cell_size_m` | `5.0` | Grid cell size in metres |
| `epochs` | `15` | Maximum training epochs |
| `patience` | `3` | Early stopping patience |
| `fill_strategy` | `LEFT_TO_RIGHT` | `LEFT_TO_RIGHT` or `BOTTOM_TO_TOP` |
| `dashboard_refresh_interval` | `1` | Dashboard poll interval in seconds |
| `num_trucks` | `2` | Number of truck controller threads |
| `polygon` | (example square) | List of `[lat, lon]` pairs defining the dump site |
