import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt


def find_latest_csv(log_dir: Path) -> Path | None:
    csv_files = sorted(log_dir.glob("color_tracking_log_*.csv"))

    if not csv_files:
        return None

    return csv_files[-1]


def load_tracking_data(csv_path: Path):
    frame_indices = []
    center_x_values = []
    center_y_values = []
    area_values = []
    directions = []
    distances = []
    actions = []

    with open(csv_path, mode="r", encoding="utf-8") as file:
        reader = csv.DictReader(file)

        for index, row in enumerate(reader):
            center_x = row.get("center_x", "")
            center_y = row.get("center_y", "")
            area = row.get("area", "")

            # 没检测到目标的帧，center_x / center_y / area 是空的，跳过
            if not center_x or not center_y or not area:
                continue

            frame_indices.append(index)
            center_x_values.append(float(center_x))
            center_y_values.append(float(center_y))
            area_values.append(float(area))
            directions.append(row.get("direction", ""))
            distances.append(row.get("distance", ""))
            actions.append(row.get("action", ""))

    return {
        "frame_indices": frame_indices,
        "center_x": center_x_values,
        "center_y": center_y_values,
        "area": area_values,
        "directions": directions,
        "distances": distances,
        "actions": actions,
    }


def plot_center_x(data, output_dir: Path):
    plt.figure()
    plt.plot(data["frame_indices"], data["center_x"])
    plt.xlabel("Frame Index")
    plt.ylabel("Center X")
    plt.title("Target Center X Over Time")
    plt.grid(True)

    output_path = output_dir / "center_x_over_time.png"
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()

    return output_path


def plot_center_y(data, output_dir: Path):
    plt.figure()
    plt.plot(data["frame_indices"], data["center_y"])
    plt.xlabel("Frame Index")
    plt.ylabel("Center Y")
    plt.title("Target Center Y Over Time")
    plt.grid(True)

    output_path = output_dir / "center_y_over_time.png"
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()

    return output_path


def plot_area(data, output_dir: Path):
    plt.figure()
    plt.plot(data["frame_indices"], data["area"])
    plt.xlabel("Frame Index")
    plt.ylabel("Area")
    plt.title("Target Area Over Time")
    plt.grid(True)

    output_path = output_dir / "area_over_time.png"
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()

    return output_path


def plot_trajectory(data, output_dir: Path):
    plt.figure()
    plt.plot(data["center_x"], data["center_y"], marker="o", markersize=2)
    plt.xlabel("Center X")
    plt.ylabel("Center Y")
    plt.title("Target Movement Trajectory")
    plt.grid(True)

    # 图像坐标系里 y 越大越靠下，所以这里反转 y 轴，更接近摄像头画面
    plt.gca().invert_yaxis()

    output_path = output_dir / "target_trajectory.png"
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()

    return output_path


def main():
    parser = argparse.ArgumentParser(description="Plot OpenCV color tracking CSV log.")
    parser.add_argument(
        "--csv",
        type=str,
        default="",
        help="Path to CSV log file. If empty, use latest CSV in logs folder.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="plots",
        help="Output folder for plots.",
    )

    args = parser.parse_args()

    log_dir = Path("logs")
    output_dir = Path(args.output)
    output_dir.mkdir(exist_ok=True)

    if args.csv:
        csv_path = Path(args.csv)
    else:
        csv_path = find_latest_csv(log_dir)

    if csv_path is None or not csv_path.exists():
        print("No CSV log file found.")
        print("Please run color_tracking_v6.py first.")
        return

    print(f"Loading CSV log: {csv_path}")

    data = load_tracking_data(csv_path)

    if not data["frame_indices"]:
        print("No valid target data found in CSV.")
        print("Maybe no target was detected during recording.")
        return

    print(f"Valid target frames: {len(data['frame_indices'])}")

    output_paths = [
        plot_center_x(data, output_dir),
        plot_center_y(data, output_dir),
        plot_area(data, output_dir),
        plot_trajectory(data, output_dir),
    ]

    print("\nPlots saved:")
    for path in output_paths:
        print(f"- {path}")


if __name__ == "__main__":
    main()