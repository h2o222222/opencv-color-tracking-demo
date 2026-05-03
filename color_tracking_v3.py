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
    """
    根据目标中心点位置，判断目标在左 / 中 / 右。
    """
    left_boundary = frame_width // 3
    right_boundary = frame_width * 2 // 3

    if center_x < left_boundary:
        return "Turn Left"
    elif center_x > right_boundary:
        return "Turn Right"
    else:
        return "Centered"


def main():
    current_color = "red"

    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("Cannot open camera.")
        return

    print("Camera opened successfully.")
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

        # 去噪
        kernel = np.ones((5, 5), np.uint8)
        mask = cv2.erode(mask, kernel, iterations=1)
        mask = cv2.dilate(mask, kernel, iterations=2)

        contours, _ = cv2.findContours(
            mask,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE,
        )

        direction = "No Target"

        # 画三等分参考线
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

                direction = get_direction(center_x, frame_width)

                # 画目标框
                cv2.rectangle(
                    frame,
                    (x, y),
                    (x + w, y + h),
                    (0, 255, 0),
                    2,
                )

                # 画中心点
                cv2.circle(
                    frame,
                    (center_x, center_y),
                    6,
                    (255, 0, 0),
                    -1,
                )

                # 显示目标信息
                target_text = f"{current_color} center=({center_x}, {center_y}) area={int(area)}"
                cv2.putText(
                    frame,
                    target_text,
                    (x, y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 0),
                    2,
                )

        # 显示控制方向
        cv2.putText(
            frame,
            f"Direction: {direction}",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            (0, 0, 255),
            3,
        )

        # 显示当前颜色
        cv2.putText(
            frame,
            f"Tracking: {current_color} | r/g/b/y switch | q quit",
            (20, 80),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 255),
            2,
        )

        cv2.imshow("Color Tracking V3 - Direction Control", frame)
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
    cv2.destroyAllWindows()
    print("Color tracking stopped.")


if __name__ == "__main__":
    main()