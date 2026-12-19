# LabMouseBQ: Individual-Level Behavior Quantification of Laboratory Mice

This repository provides the **official implementation** of the manuscript:

**An individual-level behavior quantification method for laboratory mice based on pose estimation and multi-object tracking**  
*Bo Wang et al.*

## Overview

**LabMouseBQ** is a framework for quantifying the movement and posture of individual laboratory mice from fixed overhead videos. It integrates pose estimation, multi-object tracking, and individual-level behavioral quantification to generate interpretable measurements of multiple mice observed together.

The framework consists of three main components:

- **SCAPE-Pose:** an improved YOLO26s-pose model for simultaneously detecting mouse bounding boxes and three anatomical keypoints: the nose tip, midpoint between the ears, and tail base. It incorporates SPDConv, CARAFE, and EMA to preserve spatial details, improve multiscale feature fusion, and enhance keypoint representation, respectively.
- **BoT-SORT:** a multi-object tracker that associates detections across frames and assigns individual tracking IDs, linking the detected keypoints of each mouse over time.
- **Individual-level motion and posture quantification:** the resulting keypoint sequences provide the basis for quantifying nose-tip trajectories and cumulative path lengths, head orientation and relative turning angles, and projected head and trunk segment lengths.

The inference script provides three visualization modes corresponding to nose-tip trajectories, head orientation, and body posture, together with frame-level tracking and keypoint data for downstream analysis.

## Performance

In the experiments reported in the manuscript, SCAPE-Pose achieved a bounding-box mAP@50:95 of **69.88%** and a pose mAP@50:95 of **89.27%**, compared with 67.91% and 88.34% for the YOLO26s-pose baseline. Combined with BoT-SORT, SCAPE-Pose achieved a HOTA of **83.41%**, with 10 identity switches (18 for the baseline with the same tracker).

The model-estimated cumulative nose-tip path lengths differed from manual measurements by 1.0–3.3% across five 60-second video clips. The mean absolute errors for head orientation and short-term turning angles were below 5°. In the behavioral-state analysis, combining posture and motion features increased the pooled macro-F1 from 0.688 to 0.859 across four evaluated states.

## Environment

The experiments were conducted using the following hardware and software configuration:

| Component | Specification |
| --- | --- |
| Operating system | Linux (kernel 5.14.0) |
| CPU | Intel Xeon E-2356G |
| GPU | NVIDIA RTX A2000, 12 GB |
| Python | 3.10.19 |
| PyTorch | 2.9.0 + CUDA 12.6 |
| Torchvision | 0.24.0 + CUDA 12.6 |
| cuDNN | 9.10.2 |
| Ultralytics | 8.4.6 (modified implementation) |
| OpenCV | 4.13.0.90 |
| NumPy | 2.2.6 |

From the repository root, create the reference Conda environment and install the bundled Ultralytics implementation:

```bash
conda env create -f environment.yml
conda activate SCAPE-Pose
python -m pip install --no-deps -e ./YOLO
```

The environment configuration targets Linux with an NVIDIA GPU and CUDA 12.6-compatible drivers. The local Ultralytics source is required because SCAPE-Pose contains custom modules that are not part of the standard package. Compatibility with other software versions has not been established.

## Repository Structure

```text
LabMouseBQ/
├── README.md
├── environment.yml
├── SCAPE-Pose.yaml
├── train_SCAPE-Pose.py
├── track_SCAPE-Pose.py
├── dataset/
│   └── SCAPE-Pose_dataset.yaml
├── weights/
│   └── SCAPE-Pose.pt
├── examples/
│   ├── example_01.mp4
│   ├── example_02.mp4
│   └── example_03.mp4
├── scape_pose_fix/
│   ├── check_scape.py
│   ├── install_scape.py
│   └── scape_blocks.py
└── YOLO/
    ├── CITATION.cff
    ├── pyproject.toml
    ├── README.md
    └── ultralytics/
```

| File or directory | Description |
| --- | --- |
| `SCAPE-Pose.yaml` | Network architecture of the proposed SCAPE-Pose model. |
| `train_SCAPE-Pose.py` | Model training script. |
| `track_SCAPE-Pose.py` | Pose estimation, multi-object tracking, visualization, and CSV export. |
| `dataset/` | Dataset configuration used for model training and evaluation. |
| `weights/SCAPE-Pose.pt` | Trained SCAPE-Pose model weights. |
| `examples/` | Three input video clips for demonstrating the framework. |
| `scape_pose_fix/` | Custom-module implementation and installation/checking utilities. |
| `YOLO/` | Modified Ultralytics implementation and its package configuration. |
| `environment.yml` | Reference Conda environment configuration. |

## Dataset

The dataset will be released through Hugging Face:

**[LabMouseBQ Dataset](https://huggingface.co/datasets/wangbo66/LabMouseBQ-dataset)** *(release pending)*

The pose-estimation dataset described in the manuscript contains **726 annotated images and 2,178 mouse instances**. Each instance has a bounding box and three anatomical keypoint annotations, with `mouse` as the single detection class. The original annotations also record normal activity, face grooming, and wall rearing.

| Split | Images | Mouse instances |
| --- | ---: | ---: |
| Training | 502 | 1,506 |
| Validation | 113 | 339 |
| Test | 111 | 333 |
| **Total** | **726** | **2,178** |

The configuration file is provided in `dataset/SCAPE-Pose_dataset.yaml`. After downloading the dataset, point its `path` field to the local dataset directory and ensure that the `train`, `val`, and `test` entries match the downloaded image directory structure. Preserve the keypoint definitions and ordering.

## Usage

### 1. Model Training

Training is based on the SCAPE-Pose architecture defined in `SCAPE-Pose.yaml`. In the manuscript, the model was trained for 200 epochs using a 640 × 640 input resolution and a batch size of 16.

Before training, check the model and dataset paths in `train_SCAPE-Pose.py` and `dataset/SCAPE-Pose_dataset.yaml`, and configure the available GPU and output directory as needed. Run:

```bash
python train_SCAPE-Pose.py
```

### 2. Pose Estimation, Multi-Object Tracking, and Visualization

With the provided weights and three example videos, run:

```bash
python track_SCAPE-Pose.py
```

This processes all three clips in `examples/` using the SCAPE-Pose weights and BoT-SORT. Alternatively, process a specific video:

```bash
python track_SCAPE-Pose.py \
    --model weights/SCAPE-Pose.pt \
    --source examples/example_01.mp4 \
    --device 0 \
    --imgsz 640 \
    --conf 0.30 \
    --iou 0.50 \
    --kpt-conf 0.25
```

Use `--source` to specify one or more input videos, `--device cpu` for CPU inference, or `--max-frames 150` to preview the first 150 frames of an input clip. The `--conf` and `--iou` arguments control detection confidence and the inference IoU setting, respectively. The `--kpt-conf` argument controls keypoint visibility in the rendered videos.

### 3. Outputs

Each input video is processed once, producing three synchronized annotated videos using the same detections and tracking IDs:

| Output | Visualization |
| --- | --- |
| `01_nose_trajectory.mp4` | Color-coded nose-tip trajectories with gradually fading trails. |
| `02_head_orientation.mp4` | Head-orientation arrows pointing from the ear midpoint to the nose tip. |
| `03_body_posture.mp4` | Head and trunk segments connecting the three anatomical keypoints. |

The output directory also contains `tracks.csv` (per-object bounding boxes, keypoint coordinates, confidences, and tracking IDs), `frames.csv` (per-frame timestamps and detection counts), `tracker_used.yaml`, and `run_info.json`.

By default, results are saved under `showcase_results/showcase_<timestamp>/<video_name>/`. These tracked keypoint sequences can be used for the downstream behavioral measurements described in the manuscript. The exported coordinates are in image pixels; physical path lengths and segment lengths require calibration to the arena floor plane.

## Notes

- LabMouseBQ is intended for research and academic use.
- The method was evaluated on fixed overhead videos of three laboratory mice observed together. Its performance in other camera configurations, group sizes, strains, or experimental environments requires further evaluation.
- The inference code provides detection, tracking, visualization, and coordinate export. The manuscript's quantitative analyses describe how to derive behavioral measurements from these data.

## Citation

If you use LabMouseBQ in your research, please cite the associated manuscript:

Bo Wang et al. *An individual-level behavior quantification method for laboratory mice based on pose estimation and multi-object tracking.*

## License

The repository includes a modified implementation of Ultralytics. Please refer to the [upstream Ultralytics license](https://github.com/ultralytics/ultralytics/blob/main/LICENSE). Project-level licensing information will be provided with the public release.

## Contact

For questions, issues, or collaborations, please contact:

Bo Wang — wangbo@ihb.ac.cn
