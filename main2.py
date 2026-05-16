import cv2
from ultralytics import YOLO
from ultralytics.solutions import object_counter
import datetime

def run_advanced_counter():
    # 1. Load Model
    model = YOLO("yolov8n.pt")
    
    # 2. Video Capture (Webcam or Video File)
    cap = cv2.VideoCapture(0) # '0' for webcam, "traffic.mp4" for video
    assert cap.isOpened(), "Error reading video file"
    
    # Get video properties
    w, h, fps = (int(cap.get(x)) for x in (cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT, cv2.CAP_PROP_FPS))

    # 3. Define Region/Line for Counting
    # Line points: [(x1, y1), (x2, y2)] - Screen ke beech mein ek line
    line_points = [(0, h//2), (w, h//2)] 

    # 4. Initialize Object Counter Solution
    counter = object_counter.ObjectCounter()
    counter.set_args(view_img=True,
                     reg_pts=line_points,
                     classes_names=model.names,
                     draw_tracks=True)

    print("Advanced Counter Started...")

    while cap.isOpened():
        success, frame = cap.read()
        if not success:
            break

        # 5. Object Tracking
        # Hum sirf person (0) aur car (2) ko track kar rahe hain
        tracks = model.track(frame, persist=True, show=False, classes=[0, 2])

        # 6. Process counting
        frame = counter.start_counting(frame, tracks)

        # 7. Advanced: Data Logging (Custom logic)
        # Aap counter.in_counts aur counter.out_counts se data nikaal sakte hain
        current_time = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        in_data = counter.in_counts
        out_data = counter.out_counts
        
        # Displaying Custom Analytics on Frame
        cv2.putText(frame, f"IN: {in_data}", (20, h - 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        cv2.putText(frame, f"OUT: {out_data}", (20, h - 20), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

        # Show the processed frame
        cv2.imshow("Advanced AI Counter", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    run_advanced_counter()