import cv2

video = cv2.VideoCapture("data/sample_videos/traffic.mp4")

if not video.isOpened():
    print("Error: Video not found!")
else:
    print("Video opened successfully!")

    while True:
        success, frame = video.read()

        if not success:
            break

        cv2.imshow("SafeRoad AI - Traffic Video", frame)

        if cv2.waitKey(25) & 0xFF == ord('q'):
            break

    video.release()
    cv2.destroyAllWindows()