# Alphabot Deployment Guide

This directory contains scripts for deploying GR00T on the Alphabot 7-axis manipulator with gripper.

## Files

- `convert_h5_to_lerobot.py` - Convert H5 teleop data to LeRobot V2 format

**Note**: The modality configuration for NEW_EMBODIMENT has been registered directly in `gr00t/configs/data/embodiment_configs.py` and no longer requires a separate config file.

## Step 1: Convert H5 Data to LeRobot Format

Convert your teleop H5 data to the LeRobot V2 format required by GR00T:

```bash
uv run python alphabot_deploy/convert_press_green_button.py \
    --input-dir /home/ysy/data/teleop_data/0423_press_green_button \
    --output-dir /home/ysy/data/lerobot_datasets/press_green_button \
    --cameras camera_head_image camera_chest_image \
    --task-description "Press the green button" \
    --fps 30
```

### Arguments

- `--input-dir`: Directory containing `.h5` files from teleoperation
- `--output-dir`: Output directory for LeRobot V2 dataset
- `--cameras`: List of camera names to use (must match keys in H5 files)
- `--task-description`: Task description for language annotations
- `--fps`: Video frame rate (default: 30)
- `--chunk-size`: Episodes per chunk (default: 50)

### Error Handling

The script automatically handles:
- Corrupted H5 files (skipped with warning)
- Length mismatches between qpos and images (truncated to shortest)
- Missing camera views (skipped with warning)
- Failed image decompression (episode skipped)

### Output Structure

The script generates a LeRobot V2 dataset with the following structure:

```
output_dir/
├── meta/
│   ├── info.json              # Dataset metadata
│   ├── episodes.jsonl         # Per-episode metadata
│   ├── tasks.jsonl            # Task descriptions
│   ├── modality.json          # Modality configuration (arm/gripper split)
│   └── stats.json             # Dataset statistics (for normalization)
├── data/
│   └── chunk-XXX/
│       └── episode_XXXXXX.parquet  # State and action data
└── videos/
    └── chunk-XXX/
        └── observation.images.{camera_name}/
            └── episode_XXXXXX.mp4  # Video files
```

## Step 2: Generate Dataset Statistics

After converting the data, generate normalization statistics:

```bash
uv run python gr00t/data/stats.py \
    --dataset-path /home/ysy/data/lerobot_datasets/421_422 \
    --embodiment-tag ALPHABOT
```

This will create `meta/stats.json` and `meta/relative_stats.json` required for training.

## Step 3: Fine-tune GR00T

Fine-tune the GR00T model on your Alphabot dataset:

```bash
uv run python gr00t/experiment/launch_finetune.py \
    --base-model-path nvidia/GR00T-N1.6-3B \
    --dataset-path /home/ysy/data/lerobot_datasets/alphabot_demo \
    --embodiment-tag NEW_EMBODIMENT \
    --output-dir checkpoints/alphabot_finetune \
    --max-steps 10000 \
    --save-steps 1000 \
    --global-batch-size 64 \
    --learning-rate 1e-4
```

### Key Arguments

- `--base-model-path`: Path to pre-trained GR00T model
- `--dataset-path`: Path to your LeRobot V2 dataset
- `--embodiment-tag`: Use `NEW_EMBODIMENT` for custom robots
- `--output-dir`: Directory to save checkpoints
- `--max-steps`: Total number of training steps (default: 10000)
- `--save-steps`: Checkpoint saving frequency (default: 1000)
- `--global-batch-size`: Total batch size across all GPUs (default: 64)
- `--learning-rate`: Learning rate for optimizer (default: 1e-4)
- `--num-gpus`: Number of GPUs to use (default: 1)
- `--use-wandb`: Enable Weights & Biases logging (default: False)

## Robot Configuration

### Hardware Specification
- **Joints**: 7 DOF arm
- **Gripper**: 1 DOF (width control)
- **Cameras**: 2 views (head, left)
- **Control**: Joint space (degrees, not radians)

### Modality Configuration

The NEW_EMBODIMENT modality configuration is defined in `gr00t/configs/data/embodiment_configs.py`:

**State** (8 dimensions):
- `arm`: 7 joint angles (index 0-7 in observation.state)
- `gripper`: 1 gripper width (index 7-8)

**Action** (8 dimensions):
- `arm`: 7 joint actions with **RELATIVE** control
- `gripper`: 1 gripper action with **ABSOLUTE** control

**Video**:
- 2 camera views: `camera_head_image`, `camera_left_image`
- Single frame (delta_indices=[0])

**Action Horizon**: 16 steps

## Troubleshooting

### Error: "Camera X not found"
The H5 file doesn't contain the specified camera. Check available cameras in your H5 files or adjust `--cameras` argument.

### Error: "Length mismatch"
This is automatically handled. The script truncates to the shortest sequence length.

### Error: "Stats file not found"
Run the statistics generation script (Step 2) before training.

## Data Format Details

### H5 Input Format
```
observations/
├── right_arm_joint_status (T, 7)    # 7 joint angles (degrees)
├── right_arm_gripper_width (T, 1)   # gripper width
└── images/
    ├── camera_head_image (T,)       # compressed JPEG/PNG
    └── camera_left_image (T,)
```

### LeRobot Parquet Format
Each parquet file contains:
- `observation.state`: [7 joints + 1 gripper] = 8D array
- `action`: next timestep qpos (teacher forcing)
- `timestamp`: frame timestamp
- `annotation.human.action.task_description`: task index
- `task_index`, `episode_index`, `index`
- `next.reward`, `next.done`

### Modality JSON Schema
```json
{
  "state": {
    "arm": {"start": 0, "end": 7},
    "gripper": {"start": 7, "end": 8}
  },
  "action": {
    "arm": {"start": 0, "end": 7},
    "gripper": {"start": 7, "end": 8}
  },
  "video": {
    "camera_head_image": {"original_key": "observation.images.camera_head_image"},
    "camera_left_image": {"original_key": "observation.images.camera_left_image"}
  },
  "annotation": {
    "human.action.task_description": {}
  }
}
```

## References

- [GR00T Fine-tuning Guide](../getting_started/finetune_new_embodiment.md)
- [Data Preparation Guide](../getting_started/data_preparation.md)
- [Modality Configuration Guide](../getting_started/data_config.md)
