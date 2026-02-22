import cv2
import math
import numpy as np
from collections import deque
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

CAMERA_INDEX = 0

# ---------- Utilities ----------
def dist(p1, p2):
    return math.hypot(p1[0]-p2[0], p1[1]-p2[1])

def angle(a, b, c):
    ba = np.array(a) - np.array(b)
    bc = np.array(c) - np.array(b)
    cos_ang = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc))
    return np.degrees(np.arccos(np.clip(cos_ang, -1, 1)))

# ---------- SMOOTHING ----------
smooth_data = {}
SMOOTH = 0.95

def smooth_value(face_id, key, new_val):
    if face_id not in smooth_data:
        smooth_data[face_id] = {}
    if key not in smooth_data[face_id]:
        smooth_data[face_id][key] = new_val
    else:
        smooth_data[face_id][key] = (
            SMOOTH * smooth_data[face_id][key] + (1-SMOOTH) * new_val
        )
    return smooth_data[face_id][key]

# ---------- Load MediaPipe ----------
base_options = python.BaseOptions(
    model_asset_path=r"D:\Face_Detection\Face-Shape-Detector\Pattern_Recognistion\face_landmarker.task"
)

options = vision.FaceLandmarkerOptions(
    base_options=base_options,
    output_face_blendshapes=True,
    num_faces=1   # ONLY ONE FACE
)

detector = vision.FaceLandmarker.create_from_options(options)

# ---------- Webcam ----------
cap = cv2.VideoCapture(CAMERA_INDEX)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)

# Fullscreen
cv2.namedWindow("AI Smart Face Analyzer", cv2.WND_PROP_FULLSCREEN)
cv2.setWindowProperty("AI Smart Face Analyzer",
                      cv2.WND_PROP_FULLSCREEN,
                      cv2.WINDOW_FULLSCREEN)

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape

    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame)
    result = detector.detect(mp_image)

    if result.face_landmarks:

        lm = result.face_landmarks[0]

        pts = {}
        ids = {
            "top":10, "chin":152,
            "left_cheek":234, "right_cheek":454,
            "left_jaw":172, "right_jaw":397,
            "left_temple":127, "right_temple":356,
            "left_eye1":33, "left_eye2":133,
            "right_eye1":362, "right_eye2":263,
            "left_eye_top":159, "left_eye_bottom":145,
            "right_eye_top":386, "right_eye_bottom":374
        }

        for k,i in ids.items():
            pts[k] = (int(lm[i].x*w), int(lm[i].y*h))

        left_eye_w = dist(pts["left_eye1"], pts["left_eye2"])
        right_eye_w = dist(pts["right_eye1"], pts["right_eye2"])
        pose_score = abs(left_eye_w-right_eye_w)/max(left_eye_w,right_eye_w)

        if pose_score < 0.12:

            face_len = dist(pts["top"], pts["chin"])
            face_wid = dist(pts["left_cheek"], pts["right_cheek"])

            ratio = smooth_value(0,"ratio", face_len/face_wid)
            jaw_wid = smooth_value(0,"jaw",
                       dist(pts["left_jaw"], pts["right_jaw"]))
            forehead_wid = smooth_value(0,"forehead",
                           dist(pts["left_temple"], pts["right_temple"]))
            jaw_ang = angle(pts["left_jaw"], pts["chin"], pts["right_jaw"])

            if ratio > 1.35:
                shape = "Oval"
            elif jaw_ang > 110 and jaw_wid > face_wid*0.9:
                shape = "Square"
            elif forehead_wid > jaw_wid*1.1:
                shape = "Heart"
            else:
                shape = "Round"

            symmetry_raw = 1 - abs(left_eye_w-right_eye_w)/max(left_eye_w,right_eye_w)
            symmetry = smooth_value(0,"sym", symmetry_raw)

            confidence_raw = min(1.0, symmetry*(1-pose_score))
            confidence = smooth_value(0,"conf", confidence_raw)

            attractiveness = smooth_value(
                0,"attr",(symmetry*0.6+confidence*0.4)*100)

            attention = "Looking at camera" if abs(left_eye_w-right_eye_w)<3 else "Distracted"

            face_area = (face_len*face_wid)
            if face_area < 20000:
                distance_txt="Far"
            elif face_area < 60000:
                distance_txt="Medium"
            else:
                distance_txt="Close"

            smile="No"; brow="Normal"; blink="No"

            if result.face_blendshapes:
                bs = {b.category_name:b.score for b in result.face_blendshapes[0]}
                if bs.get("mouthSmileLeft",0)+bs.get("mouthSmileRight",0) > 0.6:
                    smile="Yes"
                if bs.get("browInnerUp",0) > 0.4:
                    brow="Raised"

            left_eye_h = dist(pts["left_eye_top"], pts["left_eye_bottom"])
            right_eye_h = dist(pts["right_eye_top"], pts["right_eye_bottom"])
            if (left_eye_h+right_eye_h)/2 < 4:
                blink="Yes"

            # ---------- LEFT PANEL TEXT ----------
            x = 40
            y = 80

            for text in [
                "FACE ANALYSIS",
                "",
                f"Face Shape: {shape}",
                f"Confidence: {int(confidence*100)}%",
                f"Attractiveness: {int(attractiveness)}%",
                f"Symmetry: {int(symmetry*100)}%",
                f"Attention: {attention}",
                f"Distance: {distance_txt}",
                f"Smile: {smile}",
                f"Eyebrow: {brow}",
                f"Blink: {blink}",
                f"Forehead Width: {int(forehead_wid)}",
                f"Jaw Width: {int(jaw_wid)}",
                f"Face Ratio: {round(ratio,2)}"
            ]:
                cv2.putText(frame, text, (x,y),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0,255,0), 2)
                y += 38

    cv2.imshow("AI Smart Face Analyzer", frame)
    if cv2.waitKey(1) & 0xFF in [27, ord('q')]:
        break

cap.release()
cv2.destroyAllWindows()