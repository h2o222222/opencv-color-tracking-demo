import csv
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np


COLOR_RANGES = {
    "red": [
        (np.array([0, 100, 100]), np.array([10, 255, 255])),
        (np.array([160, 100, 100]), np.array([179, 255, 255])),
    ],
    "green": [
        (np.array([35, 80, 80]), np.array([85, 255, 255])),
    ],
    "blue": [
        (np.array([90, 80, 80]), np.array([130, 255, 255])),
    ],
    "yellow": [
        (np.array([20, 100, 100]), np.array([35, 255, 255])),
    ],
}


def build_mask(hsv, color_name):
    ranges = COLOR_RANGES[color_name]
    mask = None

    for lower, upper in ranges:
        current_mask = cv2.inRange(hsv, lower, upper)

        if mask is None:
            mask = current_mask
        else:
            mask = mask + current_mask

    return mask


def get_direction(center_x, frame_width):
    left_boundary = frame_width // 3
    right_boundary = frame_width * 2 // 3

    if center_x < left_boundary:
        return "Turn Left"
    elif center_x > right_boundary:
        return "Turn Right"
    else:
        return "Centered"


def get_distance_status(area):
    if area < 3000:
        return "Far"
    elif area < 15000:
        return "Medium"
    else:
        return "Near"


def get_control_action(direction, distance_status):
    if distance_status == "Far":
        forward_backward = "Move Forward"
    elif distance_status == "Near":
        forward_backward = "Move Backward"
    else:
        forward_backward = "Distance OK"

    if direction == "Turn Left":
        turn = "Turn Left"
    elif direction == "Turn Right":
        turn = "Turn Right"
    else:
        turn = "Direction OK"

    if forward_backward == "Distance OK" and turn == "Direction OK":
        return "Stop / Target Locked"

    return f"{turn} | {forward_backward}"


def create_csv_logger():
    log_dir = Path("logs")
    log_dir.mkdir(exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    csv_path = log_dir / f"color_tracking_log_{timestamp}.csv"

    csv_file = open(csv_path, mode="w", newline="", encoding="utf-8")
    writer = csv.writer(csv_file)

    writer.writerow([
        "time",
        "color",
        "center_x",
        "center_y",
        "area",
        "direction",
        "distance",
        "action",
    ])

    return csv_file, writer, csv_path


def main():
    current_color = "red"

    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("Cannot open camera.")
        return

    csv_file, csv_writer, csv_path = create_csv_logger()

    print("Camera opened successfully.")
    print(f"CSV log saved to: {csv_path}")
    print("Press r/g/b/y to switch color.")
    print("r = red, g = green, b = blue, y = yellow")
    print("Press q to quit.")

    while True:
        ret, frame = cap.read()

        if not ret:
            print("Failed to read frame.")
            break

        frame_height, frame_width = frame.shape[:2]

        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        mask = build_mask(hsv, current_color)

        kernel = np.ones((5, 5), np.uint8)
        mask = cv2.erode(mask, kernel, iterations=1)
        mask = cv2.dilate(mask, kernel, iterations=2)

        contours, _ = cv2.findContours(
            mask,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE,
        )

        center_x = ""
        center_y = ""
        area_value = ""
        direction = "No Target"
        distance_status = "No Target"
        control_action = "No Target"

        left_boundary = frame_width // 3
        right_boundary = frame_width * 2 // 3

        cv2.line(frame, (left_boundary, 0), (left_boundary, frame_height), (255, 255, 0), 2)
        cv2.line(frame, (right_boundary, 0), (right_boundary, frame_height), (255, 255, 0), 2)

        if contours:
            largest_contour = max(contours, key=cv2.contourArea)
            area = cv2.contourArea(largest_contour)

            if area > 500:
                x, y, w, h = cv2.boundingRect(largest_contour)

                center_x = x + w // 2
                center_y = y + h // 2
                area_value = int(area)

                direction = get_direction(center_x, frame_width)
                distance_status = get_distance_status(area)
                control_action = get_control_action(direction, distance_status)

                cv2.rectangle(
                    frame,
                    (x, y),
                    (x + w, y + h),
                    (0, 255, 0),
                    2,
                )

                cv2.circle(
                    frame,
                    (center_x, center_y),
                    6,
                    (255, 0, 0),
                    -1,
                )

                target_text = (
                    f"{current_color} center=({center_x}, {center_y}) "
                    f"area={area_value}"
                )
                cv2.putText(
                    frame,
                    target_text,
                    (x, y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 0),
                    2,
                )

        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]

        csv_writer.writerow([
            now,
            current_color,
            center_x,
            center_y,
            area_value,
            direction,
            distance_status,
            control_action,
        ])

        cv2.putText(
            frame,
            f"Direction: {direction}",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (0, 0, 255),
            2,
        )

        cv2.putText(
            frame,
            f"Distance: {distance_status}",
            (20, 80),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (255, 0, 255),
            2,
        )

        cv2.putText(
            frame,
            f"Action: {control_action}",
            (20, 120),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 255),
            2,
        )

        cv2.putText(
            frame,
            f"Tracking: {current_color} | r/g/b/y switch | q quit",
            (20, frame_height - 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 255),
            2,
        )

        cv2.imshow("Color Tracking V6 - CSV Logging", frame)
        cv2.imshow("Mask", mask)

        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):
            break
        elif key == ord("r"):
            current_color = "red"
            print("Switched to red.")
        elif key == ord("g"):
            current_color = "green"
            print("Switched to green.")
        elif key == ord("b"):
            current_color = "blue"
            print("Switched to blue.")
        elif key == ord("y"):
            current_color = "yellow"
            print("Switched to yellow.")

    cap.release()
    csv_file.close()
    cv2.destroyAllWindows()

    print("Color tracking stopped.")
    print(f"CSV log saved to: {csv_path}")


if __name__ == "__main__":
    main()