import cv2
import torch
import torch.nn as nn
import torchvision.transforms as transforms
from facenet_pytorch import InceptionResnetV1, MTCNN
from PIL import Image
import numpy as np

# --------------------------------------------------------
# 1. Device Configuration & Model Initialization
# --------------------------------------------------------
# Select GPU if available for faster processing
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

# Initialize MTCNN for high-accuracy face detection
mtcnn = MTCNN(keep_all=True, device=device)

# Initialize FaceNet for Age-Invariant Face Recognition (Pre-trained on VGGFace2)
resnet = InceptionResnetV1(pretrained='vggface2').eval().to(device)

# --------------------------------------------------------
# 2. Define Lightweight CNN for Mask Detection
# --------------------------------------------------------
class MaskClassifier(nn.Module):
    def __init__(self):
        super(MaskClassifier, self).__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2), # Output: 16 x 64 x 64
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2) # Output: 32 x 32 x 32
        )
        self.classifier = nn.Sequential(
            nn.Linear(32 * 32 * 32, 128),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(128, 2) # 2 Classes: 0 = Mask, 1 = No Mask
        )

    def forward(self, x):
        x = self.features(x)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        return x

# Initialize and load weights for the Mask Classifier
# (Note: In production, you would load your trained weights using torch.load())
mask_model = MaskClassifier().to(device)
mask_model.eval() 

# Image transformations required for the Mask Classifier (Input size: 128x128)
mask_transform = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# --------------------------------------------------------
# 3. Dummy Database for Face Recognition
# --------------------------------------------------------
# In a real system, you would populate this dictionary by passing known 
# reference images of individuals through the `resnet` model to store their embeddings.
known_face_embeddings = {} 
known_face_names = []

def compare_faces(embedding, threshold=0.6):
    """Compares an incoming face embedding against known embeddings using Euclidean Distance."""
    if not known_face_embeddings:
        return "Unknown"
    
    min_dist = float('inf')
    identity = "Unknown"
    
    for name, known_emb in known_face_embeddings.items():
        # Calculate Euclidean Distance
        distance = torch.dist(embedding, known_emb).item()
        if distance < min_dist and distance < threshold:
            min_dist = distance
            identity = name
            
    return identity

# --------------------------------------------------------
# 4. Real-Time Video Processing Pipeline
# --------------------------------------------------------
# Open the primary webcam system
video_capture = cv2.VideoCapture(0)

print("Starting video stream. Press 'q' to quit.")

while True:
    ret, frame = video_capture.read()
    if not ret:
        break

    # Convert frame color space from BGR (OpenCV standard) to RGB (PyTorch standard)
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(rgb_frame)

    # Detect faces in the frame using MTCNN
    boxes, probs = mtcnn.detect(pil_img)

    if boxes is not None:
        for box, prob in zip(boxes, probs):
            if prob < 0.90: # Skip low confidence face detections
                continue
            
            # Extract coordinates for bounding box
            x1, y1, x2, y2 = map(int, box)
            
            # Ensure coordinates stay within frame bounds
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(frame.shape[1], x2), min(frame.shape[0], y2)

            # Crop the detected face region
            face_crop = rgb_frame[y1:y2, x1:x2]
            if face_crop.size == 0:
                continue
                
            pil_face = Image.fromarray(face_crop)

            # --- Module 1: Mask Detection Inference ---
            transformed_face = mask_transform(pil_face).unsqueeze(0).to(device)
            with torch.no_grad():
                mask_outputs = mask_model(transformed_face)
                _, mask_pred = torch.max(mask_outputs, 1)
                is_masked = mask_pred.item() == 0

            # --- Module 2: Age-Invariant Face Recognition Inference ---
            # FaceNet requires a strict 160x160 size input
            facenet_transform = transforms.Compose([
                transforms.Resize((160, 160)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
            ])
            
            facenet_face = facenet_transform(pil_face).unsqueeze(0).to(device)
            with torch.no_grad():
                # Generate a 512-dimensional structural vector embedding
                face_embedding = resnet(facenet_face).flatten()
            
            # Identify the person by looking up embeddings
            name = compare_faces(face_embedding)

            # --- UI Rendering & Visualization ---
            if is_masked:
                mask_label = "Mask"
                color = (0, 255, 0) # Green border if wearing a mask
            else:
                mask_label = "No Mask"
                color = (0, 0, 255) # Red border if mask is missing

            # Draw the primary bounding box around the face
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            
            # Render HUD Text Overlay above the bounding box
            display_text = f"{name} ({mask_label})"
            cv2.putText(frame, display_text, (x1, y1 - 10), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

    # Display the real-time framework window
    cv2.imshow('Smart Mask & Age-Invariant Face Recognition System', frame)

    # Break loop safely when user presses 'q'
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Clean up resources
video_capture.release()
cv2.destroyAllWindows()