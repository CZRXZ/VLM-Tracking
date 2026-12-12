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

## Simulation images

The [candidate sheet](docs/assets/opvp-candidates.jpg) and tracking overlays
from frames [0](docs/assets/opvp-000.png), [12](docs/assets/opvp-012.png)
and [26](docs/assets/opvp-026.png) are original images from the same OPVP
MuJoCo experiment. The candidate sheet illustrates the shared target
selection step. The three frames are from the occlusion and displacement
sequence. We assembled, scaled and rendered the scene, then added
region labels, crops and tracking annotations. The images are distinct
from the generated example sequence in the CLI. Third-party material
retains its own license.

- Tabletop objects: [Google Scanned Objects, Google Research](https://research.google/blog/scanned-objects-by-google-research-a-dataset-of-3d-scanned-common-household-items/),
  [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
  MuJoCo conversions by [Kevin Zakka](https://github.com/kevinzakka/mujoco_scanned_objects/tree/6ff8d275cebfd5b47e49685e3cfbe64b20e49a3c) (MIT).
- Interior: [Private Flat](https://blenderartists.org/t/private-flat/1294642/19)
  by Flavio Della Tommasa, via [Blender demo files](https://www.blender.org/download/demo-files/),
  [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
- Desk: [LINEA 140, Innerscene](https://www.innerscene.com/tools/library/3d-parts/linea-140-walnut-writing-desk-c94a30dc).
  Additional furniture and textures: [Poly Haven](https://polyhaven.com/),
  including [Wood Floor](https://polyhaven.com/a/wood_floor) by Dimitrios Savva.
  These assets are [CC0](https://creativecommons.org/publicdomain/zero/1.0/).
- Robot models: [Dobot E6](https://github.com/Dobot-Arm/DOBOT_6Axis_ROS2_V4) (MIT),
  [Robotiq 2F-85](https://github.com/google-deepmind/mujoco_menagerie/tree/main/robotiq_2f85) (BSD-2-Clause),
  and [RealSense D435i](https://github.com/google-deepmind/mujoco_menagerie/tree/main/realsense_d435i)
  (Apache-2.0), the latter two via MuJoCo Menagerie.
