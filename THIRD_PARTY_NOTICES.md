# Third-party components

This project uses [DINOv2](https://github.com/facebookresearch/dinov2) and its
official ViT-S/14 checkpoint, published by Meta under the Apache License 2.0.
The checkpoint is fetched separately by the operator; neither its source
tree nor the checkpoint is distributed here.

The dependency manifest specifies [timm](https://github.com/huggingface/pytorch-image-models),
[PyTorch](https://github.com/pytorch/pytorch), [NumPy](https://numpy.org),
[SciPy](https://scipy.org), [Pillow](https://python-pillow.org),
[OpenCV](https://github.com/opencv/opencv-python), and optional
[RealSense SDK bindings](https://github.com/realsenseai/librealsense). Each is
installed independently under its own license. Cloud VLM use is subject to
the provider's service, privacy, and billing terms.

The repository does not redistribute third-party scene models, pretrained
weights or simulator files. The program generates its synthetic
fixture from geometric arrays and pseudorandom colors. The project's own code is licensed under the [Apache License 2.0](LICENSE).

The [camera input example](docs/assets/wrist-camera-rgb.png) is an original RGB frame from the project's wrist-mounted RealSense camera during hand–eye calibration.
