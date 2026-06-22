# DRIVER MONITORING SYSTEM (ADAS-LIKE)
# Import Libraries



# CONFIGURATION

MODEL_PATH = r"C:\Users\shiva\Downloads\Innomatics\Machine Learning\MediaPipe\Driver_Monitoring_System\face_landmarker.task"

# DRIVER MONITORING SYSTEM
import cv2
import mediapipe as mp
import numpy as np
import winsound
import time
from mediapipe.tasks import python
from mediapipe.tasks.python import vision


# Eye thresholds
EAR_THRESHOLD = 0.20
BLINK_THRESHOLD = 0.70

# Yawning threshold
MAR_THRESHOLD = 0.60

# Time thresholds
DROWSY_TIME = 1.5
MICROSLEEP_TIME = 3.0

FONT = cv2.FONT_HERSHEY_SIMPLEX


##############################
# ALARM FUNCTIONS
##############################

alarm_playing = False


def play_alarm():
    global alarm_playing

    if not alarm_playing:
        winsound.Beep(2500, 1000)
        alarm_playing = True


def stop_alarm():
    global alarm_playing
    alarm_playing = False


##############################
# MEDIAPIPE INITIALIZATION
##############################

base_options = python.BaseOptions(
    model_asset_path=MODEL_PATH
)

options = vision.FaceLandmarkerOptions(
    base_options=base_options,
    output_face_blendshapes=True,
    output_facial_transformation_matrixes=True,
    num_faces=1
)

detector = vision.FaceLandmarker.create_from_options(options)


##############################
# LANDMARK INDICES
##############################

# Eyes
LEFT_EYE = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [362, 385, 387, 263, 373, 380]

# Iris
LEFT_IRIS = [468, 469, 470, 471]
RIGHT_IRIS = [473, 474, 475, 476]

# Mouth
UPPER_LIP = 13
LOWER_LIP = 14
LEFT_MOUTH = 78
RIGHT_MOUTH = 308

# Face
NOSE = 1
CHIN = 152


##############################
# HELPER FUNCTIONS
##############################

def distance(p1, p2):
    return np.linalg.norm(np.array(p1) - np.array(p2))


def compute_ear(eye):
    A = distance(eye[1], eye[5])
    B = distance(eye[2], eye[4])
    C = distance(eye[0], eye[3])

    return (A + B) / (2 * C)


def compute_mar(landmarks):

    upper = np.array([
        landmarks[UPPER_LIP].x,
        landmarks[UPPER_LIP].y
    ])

    lower = np.array([
        landmarks[LOWER_LIP].x,
        landmarks[LOWER_LIP].y
    ])

    left = np.array([
        landmarks[LEFT_MOUTH].x,
        landmarks[LEFT_MOUTH].y
    ])

    right = np.array([
        landmarks[RIGHT_MOUTH].x,
        landmarks[RIGHT_MOUTH].y
    ])

    vertical = np.linalg.norm(upper - lower)
    horizontal = np.linalg.norm(left - right)

    mar = vertical / horizontal

    return mar


def iris_center(landmarks, indices):

    pts = []

    for idx in indices:
        pts.append([
            landmarks[idx].x,
            landmarks[idx].y
        ])

    pts = np.array(pts)

    return np.mean(pts, axis=0)


##############################
# STATE VARIABLES
##############################

closed_start = None

closed_frames = 0
total_frames = 0

state = "NORMAL"

start_time = time.time()


##############################
# CAMERA INITIALIZATION
##############################

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Cannot open camera")
    exit()


##############################
# MAIN LOOP
##############################

while True:

    success, frame = cap.read()

    if not success:
        break

    frame = cv2.flip(frame, 1)
    frame = cv2.resize(frame, (900, 600))

    h, w, _ = frame.shape

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # Dashboard Background
    overlay = frame.copy()

    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=rgb
    )

    results = detector.detect(mp_image)

    total_frames += 1
        ################################################
    # LEFT PANEL (CLEAN DASHBOARD)
    ################################################

    panel_w = 280

    overlay = frame.copy()

    cv2.rectangle(
        overlay,
        (0, 0),
        (panel_w, h),
        (20, 20, 20),
        -1
    )

    frame = cv2.addWeighted(overlay, 0.35, frame, 0.65, 0)
    def draw_text(img, text, x, y, color=(255,255,255), scale=0.6):
        cv2.putText(img, text, (x, y), FONT, scale, color, 2)

    if results.face_landmarks:

        landmarks = results.face_landmarks[0]
            ################################################
        # LEFT EYE / RIGHT EYE
        ################################################

        left_eye = [(landmarks[i].x, landmarks[i].y) for i in LEFT_EYE]
        right_eye = [(landmarks[i].x, landmarks[i].y) for i in RIGHT_EYE]

        ################################################
        # EAR CALCULATION
        ################################################

        left_ear = compute_ear(left_eye)
        right_ear = compute_ear(right_eye)

        avg_ear = (left_ear + right_ear) / 2
        # ################################################
        # # Draw Eye Contours
        # ################################################

        left_eye_pts = np.array([
            (
                int(landmarks[i].x * w),
                int(landmarks[i].y * h)
            )
            for i in LEFT_EYE
        ])

        right_eye_pts = np.array([
            (
                int(landmarks[i].x * w),
                int(landmarks[i].y * h)
            )
            for i in RIGHT_EYE
        ])

        # cv2.polylines( frame, [left_eye_pts],True,(0, 255, 0),2)

        # cv2.polylines(frame,[right_eye_pts],True,(0, 255, 0),2 )

        ################################################
        # BLINK DETECTION
        ################################################

        left_blink = 0
        right_blink = 0

        if results.face_blendshapes:

            blendshapes = results.face_blendshapes[0]

            for item in blendshapes:

                if item.category_name == "eyeBlinkLeft":
                    left_blink = item.score

                elif item.category_name == "eyeBlinkRight":
                    right_blink = item.score
        ################################################
        # EYE CLOSED DETECTION
        ################################################

        eye_closed = False

        if avg_ear < EAR_THRESHOLD or (
            left_blink > BLINK_THRESHOLD and
            right_blink > BLINK_THRESHOLD
        ):

            eye_closed = True
            closed_frames += 1

        ################################################
        # DROWSINESS TIMER
        ################################################
        bar_width = 0
        if eye_closed:

            if closed_start is None:
                closed_start = time.time()

            duration = time.time() - closed_start
            ratio = min(duration / MICROSLEEP_TIME,1)
            bar_width = int(ratio * 250)

        else:

            duration = 0
            closed_start = None
            stop_alarm()

        ################################################
        # DRIVER STATE
        ################################################

        if duration > MICROSLEEP_TIME:

            state = "MICROSLEEP"
            play_alarm()

        elif duration > DROWSY_TIME:

            state = "DROWSY"
            play_alarm()

        else:

            state = "NORMAL"
        

        ################################################
        # YAWNING DETECTION
        ################################################

        mar = compute_mar(landmarks)

        yawn_text = ""

        if mar > MAR_THRESHOLD:

            yawn_text = "YAWNING DETECTED"

        ################################################
        # GAZE DIRECTION
        ################################################

        left_iris = iris_center(landmarks, LEFT_IRIS)
        right_iris = iris_center(landmarks, RIGHT_IRIS)

        gaze_x = (left_iris[0] + right_iris[0]) / 2

        distraction = "FORWARD"

        if gaze_x < 0.42:
            distraction = "LOOKING LEFT"

        elif gaze_x > 0.58:
            distraction = "LOOKING RIGHT"

        ################################################
        # HEAD DOWN DETECTION
        ################################################

        nose_y = landmarks[NOSE].y
        chin_y = landmarks[CHIN].y

        head_distance = chin_y - nose_y

        head_down = False

        if head_distance < 0.12:

            head_down = True

        draw_text(frame, f"HeadDist: {head_distance:.3f}", 20, 320)
        draw_text(frame, f"GazeX: {gaze_x:.3f}", 20, 350)
        ################################################
        # PHONE DISTRACTION
        ################################################

        phone_distraction = False

        if head_down and (0.45 < gaze_x < 0.55):

            phone_distraction = True

        ################################################
        # PERCLOS
        ################################################

        perclos = (closed_frames /max(total_frames, 1)) * 100

        ################################################
        # DISPLAY VALUES
        ################################################
        # LEFT PANEL METRICS

        draw_text(frame, "DRIVER METRICS", 20, 40, (0,255,255), 0.8)

        draw_text(frame, f"EAR : {avg_ear:.2f}", 20, 90)
        draw_text(frame, f"MAR : {mar:.2f}", 20, 130)
        draw_text(frame, f"PERCLOS : {perclos:.1f}%", 20, 170)

        draw_text(frame, f"STATE : {state}", 20, 220,
                  (0,255,0) if state=="NORMAL" else (0,0,255))

        draw_text(frame, f"GAZE : {distraction}", 20, 270)

        # ################################################
        # # IRIS POINTS (ONLY CLEAN MARKERS)
        # ################################################

        # cv2.circle(frame,
        #            (int(left_iris[0]*w), int(left_iris[1]*h)),
        #            3, (0,0,255), -1)

        # cv2.circle(frame,
        #            (int(right_iris[0]*w), int(right_iris[1]*h)),
        #            3, (0,0,255), -1)
        

        ################################################
        # DROWSINESS BAR
        ################################################

        cv2.rectangle(frame, (20, 420), (270, 450), (80,80,80), -1)
        cv2.rectangle(frame, (20, 420), (20 + bar_width, 450), (0,0,255), -1)

        cv2.putText(frame, "DROWSINESS", (20, 410),
                    FONT, 0.6, (255,255,255), 2)
        

        ################################################
        # WARNINGS
        ################################################
        warning_text = ""

        if phone_distraction:
            warning_text = "PHONE DISTRACTION"

        elif head_down:
            warning_text = "HEAD DOWN DETECTED"

        elif yawn_text:
            warning_text = yawn_text

        # Draw warning box only if needed
        if warning_text:

            cv2.rectangle(
                frame,
                (0, h - 70),
                (w, h),
                (0, 0, 255),
                -1
            )

            cv2.putText(
                frame,
                warning_text,
                (20, h - 25),
                FONT,
                1,
                (255, 255, 255),
                2
            )

        ################################################
        # DRIVER STATE COLOR
        ################################################

        if state == "NORMAL":
            color = (0, 255, 0)

        elif state == "DROWSY":
            color = (0, 255, 255)

        else:
            color = (0, 0, 255)

        cv2.rectangle(frame, (250, 20), (650, 80), color, -1)
        cv2.putText(frame, f"STATUS: {state}", (280, 60),
                    FONT, 1, (255,255,255), 3)

    ####################################################
    # SHOW WINDOW
    ####################################################

    cv2.imshow(
        "Driver Monitoring System",
        frame
    )

    key = cv2.waitKey(1)

    if key == 27:
        break


cap.release()
cv2.destroyAllWindows()
stop_alarm()
