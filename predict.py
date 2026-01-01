import torch
import json
import os
import numpy as np
from PIL import Image, ImageDraw
from torchvision import transforms
from model import MultiModalModel
from data_loader import get_dataloader

def get_target_center(img_pil, color_name):
    # Map color names to RGB values
    color_map = {
        'Red': (255, 0, 0),
        'Green': (0, 255, 0),
        'Blue': (0, 0, 255)
    }
    target_rgb = color_map.get(color_name)
    if not target_rgb:
        return np.array([0, 0])
    
    img_np = np.array(img_pil)
    # Find pixels with the exact color
    mask = np.all(img_np == target_rgb, axis=-1)
    coords = np.argwhere(mask)
    
    if len(coords) == 0:
        return np.array([0, 0])
    
    # Calculate center of mass (y, x) -> (x, y)
    center_y, center_x = coords.mean(axis=0)
    return np.array([center_x, center_y])

def predict():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # 1. Load vocab and model
    with open('vocab.json', 'r') as f:
        vocab = json.load(f)
    
    model = MultiModalModel(len(vocab)).to(device)
    model.load_state_dict(torch.load('model.pth', map_location=device))
    model.eval()

    # 2. Get test samples
    test_loader, _ = get_dataloader('d:/dsventure-assignment', split='test_data', batch_size=32, vocab=vocab, shuffle=False)
    
    # 3. Evaluation metrics
    total_distance_error = 0
    total_samples = 0
    
    unnormalize = transforms.Normalize(
        mean=[-0.485/0.229, -0.456/0.224, -0.406/0.225],
        std=[1/0.229, 1/0.224, 1/0.225]
    )

    with torch.no_grad():
        for images, tokens, _ in test_loader:
            images, tokens = images.to(device), tokens.to(device)
            outputs = model(images, tokens)
            
            # Convert predictions to pixel coordinates (128x128)
            predicted_paths = outputs * 128.0
            
            for i in range(len(images)):
                sample_idx = total_samples
                ann_path = os.path.join('d:/dsventure-assignment/test_data/annotations', f"{sample_idx:06d}.json")
                
                with open(ann_path, 'r') as f:
                    ann = json.load(f)
                
                # Get the unnormalized image to find color centers
                img_tensor = unnormalize(images[i]).cpu()
                img_pil = transforms.ToPILImage()(img_tensor)
                
                # Find target center from image
                target_color = ann['target']['color']
                last_gt_point = get_target_center(img_pil, target_color)
                
                last_pred_point = predicted_paths[i][-1].cpu().numpy()
                
                # Euclidean distance error at the destination
                dist = np.sqrt(np.sum((last_pred_point - last_gt_point)**2))
                total_distance_error += dist
                total_samples += 1

                # Save first 5 visualizations
                if total_samples <= 5:
                    draw = ImageDraw.Draw(img_pil)
                    path = predicted_paths[i].cpu().numpy()
                    for j in range(len(path) - 1):
                        draw.line([tuple(path[j]), tuple(path[j+1])], fill='red', width=2)
                    for point in path:
                        x, y = point
                        draw.ellipse([x-2, y-2, x+2, y+2], fill='blue')
                    img_pil.save(f'prediction_{total_samples-1}.png')
                    print(f"Saved prediction_{total_samples-1}.png")

    avg_error = total_distance_error / total_samples
    # Accuracy is high if error is low compared to image size (128)
    accuracy = max(0, 100 * (1 - avg_error / 128)) 
    print(f"\n--- Evaluation Results ---")
    print(f"Average Destination Error: {avg_error:.2f} pixels")
    print(f"Estimated Accuracy Score: {accuracy:.2f}%")


if __name__ == '__main__':
    if not os.path.exists('model.pth'):
        print("Model file not found. Please run train.py first.")
    else:
        predict()
