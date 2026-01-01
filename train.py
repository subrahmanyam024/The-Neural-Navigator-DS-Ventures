import torch
import torch.nn as nn
import torch.optim as optim
from data_loader import get_dataloader
from model import MultiModalModel
import matplotlib.pyplot as plt
from tqdm import tqdm
import os

def train():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # 1. Data Loader
    train_loader, vocab = get_dataloader('d:/dsventure-assignment', split='data', batch_size=32)
    
    # 2. Model
    model = MultiModalModel(len(vocab)).to(device)
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.MSELoss()

    # 3. Training Loop
    epochs = 20
    losses = []

    model.train()
    for epoch in range(epochs):
        epoch_loss = 0
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs}")
        for images, tokens, paths in pbar:
            images, tokens, paths = images.to(device), tokens.to(device), paths.to(device)
            
            optimizer.zero_grad()
            outputs = model(images, tokens)
            loss = criterion(outputs, paths)
            loss.backward()
            optimizer.step()
            
            epoch_loss += loss.item()
            pbar.set_postfix({'loss': loss.item()})
            
        avg_loss = epoch_loss / len(train_loader)
        losses.append(avg_loss)
        print(f"Epoch {epoch+1} Average Loss: {avg_loss:.6f}")

    # 4. Save model and results
    torch.save(model.state_dict(), 'model.pth')
    with open('vocab.json', 'w') as f:
        import json
        json.dump(vocab, f)

    plt.figure()
    plt.plot(losses)
    plt.title('Training Loss')
    plt.xlabel('Epoch')
    plt.ylabel('MSE Loss')
    plt.savefig('loss_curve.png')
    print("Training complete. Model saved to model.pth, loss curve to loss_curve.png")

if __name__ == '__main__':
    train()
