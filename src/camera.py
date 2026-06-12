import cv2
from .config import (
    camera_open_error_message,
    get_camera_index,
    get_camera_name,
    open_camera,
    probe_cameras,
)


def main():
    camera_index = get_camera_index()
    print(f"Configured camera index: {camera_index} (config/face_locking.json)")

    camera_name = get_camera_name()
    if camera_name:
        print(f"Configured camera name: {camera_name}")

    working = probe_cameras()
    if working:
        print("Detected cameras:")
        for item in working:
            print(f"  - {item}")
    else:
        print("No camera returned a frame during probe.")

    cap = open_camera(camera_index)
    if cap is None:
        raise RuntimeError(camera_open_error_message(camera_index))

    print("Camera test. Press 'q' to quit.")

    while True:
        ok, frame = cap.read()
        if not ok:
            print("Failed to read frame.")
            break

        cv2.imshow("Camera Test", frame)
        if (cv2.waitKey(1) & 0xFF) == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
