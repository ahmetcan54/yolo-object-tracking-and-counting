"""
problem tanimi : video üzerinden yolo ile insanlarin saga mi sola mi ilerledigini tespit etmek


data : https://www.kaggle.com/datasets/khitthanhnguynphan/crowduit
"""

#import libraries
import cv2
import numpy as np
from ultralytics import YOLO

#modeli yukleme
model = YOLO("yolov8n.pt")

#video dosyasi  acilma
cap = cv2.VideoCapture("2.mp4")


#1 frame oku ve kontrol et
ret, frame = cap.read()
if not ret:
    exit("video acilamiyor")

#yeniden boyutlandirma
frame = cv2.resize(frame, (0,0), fx=0.6, fy=0.6)
frame_height, frame_width = frame.shape[:2]

#ortaya dikey cizgi  bu cizgiyi gecenleri count et
line_x = int(frame_width * 0.5)
offset = 10

#sayaclar
giren = 0
cikan = 0
counted_ids = set()
person_last_x = {}

#yolo ile insan say

while True:
    ret, frame = cap.read()
    if not ret:
        break
    
    frame = cv2.resize(frame, (0,0), fx=0.6, fy=0.6)

    results = model.track(frame, persist = True, stream = False, conf = 0.25, iou =0.3 ,tracker = "bytetrack.yaml")

    if results[0].boxes.id is not None: #eger takip edilen obje varsa
        ids = results[0].boxes.id.int().tolist() # tum idleri almis olduk
        classes = results[0].boxes.cls.int().tolist() # tum classlari almis olduk
        xyxy = results[0].boxes.xyxy # koordinatlar

        for i, box in enumerate(xyxy):
            cls_id = classes[i]
            track_id = ids[i]
            class_name = model.names[cls_id]

            if class_name != "person": #sadece insanlari al
                continue

            # koodinatlari ve bulunan insanlarin merkezleri 
            x1, y1, x2, y2 =map(int, box)
            cx = int((x1+x2)/2)
            cy = int((y1+y2)/2)

            previous_x = person_last_x.get(track_id, None)
            person_last_x[track_id] = cx

            if previous_x is not None:
                # sagdan sola gecenler
                if previous_x >line_x >= cx:
                    if track_id not in counted_ids:
                        cikan += 1
                        counted_ids.add(track_id)
                # soldan saga gecenler
                elif previous_x < line_x <= cx:
                    if track_id not in counted_ids:
                        giren += 1
                        counted_ids.add(track_id)

            #kutulari cizdirme
            cv2.rectangle(frame, (x1,y1),(x2,y2), (0,255,0), 2)
            cv2.putText(frame, f"ID: {track_id}", (x1,y1-8), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,255), 2)
            cv2.circle(frame, (cx, cy), 4, (255,0,0), -1)

    cv2.line(frame, (line_x, 0), (line_x, frame_height), (0,0,255), 2)

    #sayaclari ayarla
    cv2.putText(frame, f"giren(saga): {giren}", (10,30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)
    cv2.putText(frame, f"cikan(sola): {cikan}", (10,60), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,0,255), 2)

    cv2.imshow("avm yon takibi", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break 


cap.release()
cv2.destroyAllWindows()