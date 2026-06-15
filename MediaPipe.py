import cv2
import mediapipe as mp
import csv

mp_pose = mp.solutions.pose
pose = mp_pose.Pose()

cap = cv2.VideoCapture("test.mp4")

file = open('pose_data.csv', mode='w', newline='')
writer = csv.writer(file)

while cap.isOpened():
    ret, frame = cap.read()

    if not ret:
        break

    image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = pose.process(image)

    if results.pose_landmarks:
        coords = []

        for lm in results.pose_landmarks.landmark:
            coords.append(lm.x)
            coords.append(lm.y)

        writer.writerow(coords)

cap.release()
file.close()