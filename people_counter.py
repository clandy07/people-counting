import cv2
import numpy as np
from datetime import datetime

def load_yolo():
    # Load YOLO model
    net = cv2.dnn.readNet("yolov4-tiny.weights", "yolov4-tiny.cfg")
    layer_names = net.getLayerNames()
    output_layers = [layer_names[i - 1] for i in net.getUnconnectedOutLayers()]
    return net, output_layers

def detect_people(frame, net, output_layers):
    height, width = frame.shape[:2]
    
    # Increase minimum height threshold
    min_height = int(height * 0.25)  # 25% of frame height
    
    # Prepare image for YOLO
    blob = cv2.dnn.blobFromImage(frame, 0.00392, (416, 416), (0, 0, 0), True, crop=False)
    net.setInput(blob)
    outs = net.forward(output_layers)
    
    # Information to display on screen
    boxes = []
    confidences = []
    
    # Showing information on the screen
    for out in outs:
        for detection in out:
            scores = detection[5:]
            class_id = np.argmax(scores)
            confidence = scores[class_id]
            
            # We only want to detect people (class_id 0 in COCO dataset)
            if class_id == 0 and confidence > 0.6:  # Increased confidence threshold
                # Object detected
                center_x = int(detection[0] * width)
                center_y = int(detection[1] * height)
                w = int(detection[2] * width)
                h = int(detection[3] * height)

                # Rectangle coordinates
                x = int(center_x - w / 2)
                y = int(center_y - h / 2)

                # Only add detection if height is above minimum threshold
                if h >= min_height:
                    boxes.append([x, y, w, h])
                    confidences.append(float(confidence))
    
    # Apply non-maximum suppression to remove overlapping boxes
    indexes = cv2.dnn.NMSBoxes(boxes, confidences, 0.6, 0.4)  # Increased NMS threshold
    
    return [boxes[i] for i in indexes]

def count_people():
    cap = cv2.VideoCapture('input_video.mp4')
    net, output_layers = load_yolo()
    
    # Get input video properties
    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    
    # Initialize video writer
    output_path = 'output_video.mp4'
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (frame_width, frame_height))
    
    # Initialize counter and tracking
    count = 0
    tracked_people = {}
    next_id = 0  # Unique ID counter
    frame_count = 0
    debug = True
    
    # Update parameters
    count_point_x = 1232
    count_point_y = 722
    detection_radius = 65
    min_frames_before_counting = 5  # New parameter
    max_matching_distance = 100  # New parameter
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
            
        frame_count += 1
        current_boxes = detect_people(frame, net, output_layers)
        
        # Initialize matched_detections set
        matched_detections = set()
        matched_tracks = set()
        
        # Draw counting point and detection area
        cv2.circle(frame, (count_point_x, count_point_y), 5, (0, 0, 255), -1)
        cv2.circle(frame, (count_point_x, count_point_y), detection_radius, (0, 255, 0), 2)
        
        # Process detections
        current_detections = []
        for box in current_boxes:
            x, y, w, h = box
            center_y = y + h//2
            center_x = x + w//2
            current_detections.append((center_x, center_y, w, h))
        
        # Update tracking and counting
        for person_id in list(tracked_people.keys()):
            if frame_count - tracked_people[person_id]['last_seen'] > 15:
                continue
                
            track = tracked_people[person_id]
            
            # Find closest detection
            min_dist = float('inf')
            best_match = -1
            
            for i, (cx, cy, w, h) in enumerate(current_detections):
                if i in matched_detections:
                    continue
                
                dist = ((cx - track['last_x'])**2 + (cy - track['last_y'])**2)**0.5
                if dist < min_dist and dist < max_matching_distance:  # Changed from w to max_matching_distance
                    min_dist = dist
                    best_match = i
            
            if best_match >= 0:
                cx, cy, w, h = current_detections[best_match]
                matched_detections.add(best_match)  # Add this line to prevent double matching
                track['last_x'] = cx
                track['last_y'] = cy
                track['frames_visible'] += 1
                track['last_seen'] = frame_count
                
                # Check if person is near counting point and has been tracked long enough
                distance_to_point = ((cx - count_point_x)**2 + (cy - count_point_y)**2)**0.5
                
                if (not track['counted'] and 
                    distance_to_point <= detection_radius and 
                    track['frames_visible'] >= min_frames_before_counting):
                    count += 1
                    track['counted'] = True
                    if debug:
                        print(f"COUNTED: Person {person_id} at distance {distance_to_point:.2f}")
                        print(f"Frames visible: {track['frames_visible']}")

        # Create new tracks for unmatched detections
        for i, (cx, cy, w, h) in enumerate(current_detections):
            if i not in matched_detections:
                person_id = f"person_{next_id}"
                next_id += 1
                tracked_people[person_id] = {
                    'initial_y': cy,
                    'last_x': cx,
                    'last_y': cy,
                    'counted': False,
                    'frames_visible': 1,
                    'last_seen': frame_count
                }
                if debug:
                    print(f"New person {person_id} initialized at ({cx}, {cy})")
        
        # Draw debug visualization
        for person_id, track in tracked_people.items():
            if frame_count - track['last_seen'] <= 15:
                x = int(track['last_x'])
                y = int(track['last_y'])
                cv2.putText(frame, f"ID:{person_id}", (x-20, y-10), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
                cv2.circle(frame, (x, y), 4, (0, 0, 255), -1)
        
        # Add counter and debug info to frame
        cv2.putText(frame, f'Count: {count}', (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        
        # Write the frame to output video
        out.write(frame)
        
        cv2.imshow('Frame', frame)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    # Release everything
    cap.release()
    out.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    count_people()