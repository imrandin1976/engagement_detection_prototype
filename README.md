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
2. **Select ONNX Model** – a drop-down list of all `.onnx` files found in the models folder. The names follow
   the pattern `<architecture>\seed_<seed>\<precision>.onnx`, for example `efficientformer_l1\seed_2023\fp32.onnx`.
   Seven architectures are provided (MobileNetV2, ResNet-18, SqueezeNet1.1, MobileNetV3-Small, EfficientNet-B0,
   TinyViT-5M, EfficientFormer-L1), each trained with five seeds (42, 101, 777, 1234, 2023) and exported in
   fp32, fp16 and int8. The paper reports the fp32 models only. [Confirm that this list is correct.]
3. **Start Feed / Stop Feed** – the green button starts the camera and the classifier; it turns red and reads
   *Stop Feed* while running. The camera and model lists are locked while the feed is running.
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

- Captures webcam frames and resizes them to 224 × 224 pixels.
- Normalises them with the ImageNet mean and standard deviation.
- Runs the selected ONNX model and draws P(Engaged) and P(Disengaged) for every frame.
- Processes frames in memory on the device. [Confirm: nothing is sent over the network. The example images
  above were saved snapshots; describe how snapshots are saved (automatically or on a key/button) and confirm
  that frames are not saved otherwise.]

## Model and runtime

| Item | Value |
|---|---|
| Recommended model | TinyViT-5M (224), two-stage fine-tuned, ONNX fp32 [state which seed] |
| Runtime | ONNX Runtime [version], CPU [add the GPU/CPU provider used] |
| Tested on | [laptop and operating system] |
| Typical speed | [frames per second on that device] |

Model weights: [link to the released ONNX files, or say they are available on request].

## Install and run

```bash
git clone [repository URL]
cd [repository folder]
python -m venv .venv && source .venv/bin/activate     # on Windows: .venv\Scripts\activate
pip install -r requirements.txt
python [app file name].py
```

Then choose the camera and the model, and press *Start Feed*. [Adjust to the real script, folder and options.]

## Privacy

By design, frames are processed on the device and are not transmitted. In the proposed framework only
timestamps of disengagement would be sent to a server. No threat model or formal privacy evaluation has been
carried out, and the server-side part of the framework is not included here.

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

[Choose a license, for example MIT or Apache-2.0, for the code.] Please cite the paper if you use this work.
