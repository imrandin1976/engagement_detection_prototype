# Real-Time Behavioral Engagement Classifier (ONNX) – prototype

Companion prototype for the paper *Comparison of Lightweight Deep Learning Models for On-Device Learner
Disengagement Detection in Massive Open Online Courses* [add the full citation or DOI after acceptance].

The application reads frames from a webcam, classifies each frame as **Engaged** or **Disengaged** with a
lightweight image model exported to ONNX, and shows the class probabilities on the live video. It is a
demonstration of the models evaluated in the paper, used to see how they behave in different rooms and lighting.
It is not a validated product, and the screenshots below are an illustration, not a measurement of accuracy.

## The interface

| 1. Choose the camera and the model | 2. Live classification |
|---|---|
| ![Model selection](docs/images/ui_model_selection.png) | ![Live feed](docs/images/ui_live_feed.png) |

1. **Select Camera** – a drop-down list of the cameras found on the computer (for example *Camera Index 0*).
2. **Select ONNX Model** – a drop-down list of all `.onnx` files found in the `models/` folder (subfolders are
   searched too). The names follow the pattern `<architecture>\seed_<seed>\<precision>.onnx`, for example
   `efficientformer_l1\seed_2023\fp32.onnx`.
   Seven architectures are provided (MobileNetV2, ResNet-18, SqueezeNet1.1, MobileNetV3-Small, EfficientNet-B0,
   TinyViT-5M, EfficientFormer-L1), each trained with five seeds (42, 101, 777, 1234, 2023) and exported in
   fp32, fp16 and int8. The paper reports the fp32 models only. [Confirm that this list is correct.]
3. **Start Feed / Stop Feed** – the green button loads the selected model, starts the camera and the classifier;
   it turns red and reads *Stop Feed* while running. The camera and model lists are locked while the feed is
   running. While the feed runs, a **Capture Screenshot** button saves the current annotated frame (see Privacy).
4. **Overlay** – each frame shows the predicted class (*Engaged* in green, *Disengaged* in red) and the
   confidence, with both class probabilities, for example `Confidence: 90.15% (Eng: 90.2%, Dis: 9.8%)`.
5. **Status bar** – at the bottom of the window (*Ready to start* before the feed begins).

## Examples in different places and lighting

The pairs below were taken with the application in a daylight corridor and in an indoor hall, to check how the
models react outside the laboratory. Model used for these frames: [state the architecture, seed and precision].

| Place | Engaged | Disengaged |
|---|---|---|
| Corridor, daylight | ![](docs/images/capture_corridor_engaged_a.png)<br>Engaged, 99.85% | ![](docs/images/capture_corridor_disengaged_phone.png)<br>Disengaged (phone call), 99.99% |
| Corridor, daylight | ![](docs/images/capture_corridor_engaged_b.png)<br>Engaged, 98.63% | ![](docs/images/capture_corridor_disengaged_looking_away.png)<br>Disengaged (looking away), 100.00% |
| Indoor hall | ![](docs/images/capture_hall_engaged.png)<br>Engaged, 99.97% | ![](docs/images/capture_hall_disengaged_looking_away.png)<br>Disengaged (looking away), 99.50% |
| Library | ![](docs/images/capture_library_engaged_looking_down.png)<br>Engaged, 61.64% (looking down) | ![](docs/images/capture_library_disengaged_phone.png)<br>Disengaged (phone call), 99.92% |

These are eight hand-picked frames. They show that the application gives the expected label in these rooms and
lighting conditions; they do not measure accuracy or robustness (see the paper for the evaluation). The
lower-confidence case (library, looking down) is included on purpose: the model is less certain when the
learner looks down without a clear off-task cue.

All persons shown gave written permission for their images to be published. No DAiSEE images are shown.

## What it does

- Finds the available cameras (indices 0 to 4) and the `.onnx` files in `models/` when it starts.
- Reads webcam frames and flips them horizontally for display.
- Preprocesses each frame as the code does it: resize to 256 pixels, centre crop to 224 × 224 pixels, ImageNet
  mean and standard deviation. [Note for the authors: the training pipeline in the paper resizes images directly to
  224 × 224 without a crop; state here whether the same preprocessing was used when the models were exported and
  tested, or change the app to match.]
- Runs the selected ONNX model on the frame and draws the predicted class and both class probabilities on it. The
  model runs on the GPU if ONNX Runtime finds a CUDA provider, and otherwise on the CPU.
- Keeps frames only in memory. A frame is written to disk only when the user presses **Capture Screenshot**; it is
  then saved as `captures/engagement_capture_<timestamp>.png`. Nothing is sent over the network.

## Model and runtime

| Item | Value |
|---|---|
| Recommended model | TinyViT-5M (224), two-stage fine-tuned, ONNX fp32 [state which seed] |
| Runtime | ONNX Runtime 1.23.2 [confirm with `pip show onnxruntime`], CPU provider |
| Tested on | Dell Latitude 5580 laptop (Intel Core i7, 7th generation, 32 GB RAM), Windows 10 [confirm] |
| Typical speed | [frames per second measured in the app on that laptop; the app classifies every frame it reads] |

Model weights: [link to the released ONNX files, or say they are available on request].

## Install and run

```bash
git clone https://github.com/imrandin1976/engagement_detection_prototype.git
cd engagement_detection_prototype
python -m venv .venv
.venv\Scripts\activate            # Windows; on Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
python app2.py
```

Put the `.onnx` files in the `models/` folder (any subfolders are fine), then run the app, choose the camera and
the model, and press *Start Feed*. Tkinter comes with the standard Python installer on Windows; on Linux install
it with your package manager (for example `sudo apt install python3-tk`).

## Privacy

By design, frames are processed on the device and are not transmitted. They are kept only in memory, and a frame
is saved to the `captures/` folder only when the user presses *Capture Screenshot*. The example images in this
README were taken that way, with the written permission of the people shown. In the proposed framework only
timestamps of disengagement would be sent to a server. No threat model or formal privacy evaluation has been
carried out, and the server-side part of the framework is not included here. Do not commit your own screenshots
of other people to a public repository.

## Results in the paper

Accuracy, F1-score and AUC-ROC of the seven models on a 660-image test set from 10 participants and on 1062
images from another institute, and latency on a laptop and a smartphone, are reported in the paper.
Summary: [add two or three numbers after the final version of the tables].

## Data

No training or test images are included in this repository except the example frames above. The development
data cannot be shared because of participant privacy. The 173 frames taken from DAiSEE cannot be shared because
the permission to use them does not allow publication.

## Known limitations

- It classifies single frames and uses no temporal context.
- It was trained on laboratory images with a few non-laboratory frames. Other cameras, rooms and lighting
  may give worse results.
- Looking away or looking down briefly is not always disengagement; labels reflect observable behaviour only.
- It must not be used to grade, rank or monitor learners without their informed consent.

## License and citation

The code in this repository is released under the **MIT License** (see `LICENSE`).
The example images in `docs/images/` show participants who agreed to their publication in the paper and in this
README. They are **not** covered by the MIT License and must not be reused or redistributed.
The ONNX model files were fine-tuned from ImageNet-pretrained backbones (torchvision / timm); please check the
licenses of those backbones before reusing the weights. [Delete this paragraph's last sentence if you do not
upload the weights.]

If you use this work, please cite:

> Imranuddin, M. Sajjad, N. Fayyaz, A. S. Imran. *Comparison of Lightweight Deep Learning Models for On-Device
> Learner Disengagement Detection in Massive Open Online Courses*. Manuscript under review, 2026.
> [Replace with the final reference or DOI after acceptance.]
