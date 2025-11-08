import cv2
from ultralytics import YOLO
import torch

CONFIG = {
    'model': 'yolov8n.pt',
    'conf_threshold': 0.5,
    'processing_size': 640
}

device = 'cuda' if torch.cuda.is_available() else 'cpu'
model = YOLO(CONFIG['model'])
model.to(device)

camera_index = 1
cap = cv2.VideoCapture(camera_index)

if not cap.isOpened():
    print("Ошибка: Не удалось подключиться к дополнительной камере, пробуем основную...")
    camera_index = 0
    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        print("Ошибка: Не удалось подключиться ни к одной камере")
        exit()

print("Детекция объектов. Нажмите 'q' для выхода")
print("Нажмите 'r' для переключения камеры")

CATEGORY_COLORS = {
    'person': (0, 255, 0),        # Зеленый
    'vehicle': (255, 0, 0),       # Синий
    'animal': (255, 255, 0),      # Желтый
    'food': (0, 255, 255),        # Голубой
    'electronic': (255, 0, 255),  # Пурпурный
    'furniture': (128, 0, 128),   # Фиолетовый
    'other': (0, 165, 255)        # Оранжевый
}

def get_category_color(class_name):
    if class_name == 'person':
        return CATEGORY_COLORS['person']
    elif class_name in ['car', 'bus', 'truck', 'motorcycle', 'bicycle', 'train', 'airplane']:
        return CATEGORY_COLORS['vehicle']
    elif class_name in ['cat', 'dog', 'bird', 'horse', 'sheep', 'cow', 'elephant', 'bear']:
        return CATEGORY_COLORS['animal']
    elif class_name in ['apple', 'banana', 'orange', 'pizza', 'cake', 'bottle', 'cup']:
        return CATEGORY_COLORS['food']
    elif class_name in ['laptop', 'cell phone', 'tv', 'keyboard', 'mouse']:
        return CATEGORY_COLORS['electronic']
    elif class_name in ['chair', 'couch', 'bed', 'dining table']:
        return CATEGORY_COLORS['furniture']
    else:
        return CATEGORY_COLORS['other']

def switch_camera(current_index):
    cap.release()
    new_index = (current_index + 1) % 2 
    new_cap = cv2.VideoCapture(new_index)
    
    if new_cap.isOpened():
        print(f"Переключено на камеру {new_index}")
        return new_cap, new_index
    else:
        print(f"Не удалось подключиться к камере {new_index}, возврат к камере {current_index}")
        new_cap = cv2.VideoCapture(current_index)
        return new_cap, current_index


cv2.namedWindow('Object Detection', cv2.WINDOW_NORMAL)

cv2.resizeWindow('Object Detection', 800, 600)

with torch.no_grad():
    while True:
        success, frame = cap.read()
        if not success:
            print("Ошибка чтения кадра, попытка переподключения...")
            cap, camera_index = switch_camera(camera_index)
            continue
        
        results = model(
            frame, 
            conf=CONFIG['conf_threshold'],
            imgsz=CONFIG['processing_size'],
            verbose=False
        )
        
        if results[0].boxes is not None:
            boxes = results[0].boxes.xyxy.cpu().numpy()
            class_ids = results[0].boxes.cls.int().cpu().tolist()
            
            for box, class_id in zip(boxes, class_ids):
                x1, y1, x2, y2 = box.astype(int)
                class_name = model.names[class_id]
                color = get_category_color(class_name)
                
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                
                label = f"{class_name}"
                label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)[0]
                
                cv2.rectangle(frame, (x1, y1 - label_size[1] - 10), 
                            (x1 + label_size[0], y1), (0, 0, 0), -1)
                
                cv2.putText(frame, label, (x1, y1 - 5), 
                          cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        cv2.imshow('Object Detection', frame)
        
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('r'):
            cap, camera_index = switch_camera(camera_index)

cap.release()
cv2.destroyAllWindows()