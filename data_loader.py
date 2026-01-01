import os
import json
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
import numpy as np

class NeuralNavigatorDataset(Dataset):
    def __init__(self, root_dir, split='data', transform=None, vocab=None):
        self.root_dir = os.path.join(root_dir, split)
        self.transform = transform
        self.metadata_path = os.path.join(self.root_dir, 'metadata.json')
        
        with open(self.metadata_path, 'r') as f:
            self.metadata = json.load(f)
            
        self.samples = self.metadata['samples']
        
        if vocab is None:
            self.vocab = self._build_vocab()
        else:
            self.vocab = vocab
            
    def _build_vocab(self):
        words = set()
        for sample in self.samples:
            for word in sample['text'].replace(',', '').split():
                words.add(word)
        vocab = {word: i + 1 for i, word in enumerate(sorted(list(words)))}
        vocab['<PAD>'] = 0
        return vocab

    def tokenize(self, text):
        return [self.vocab.get(word, 0) for word in text.replace(',', '').split()]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        img_path = os.path.join(self.root_dir, 'images', sample['image_file'])
        ann_path = os.path.join(self.root_dir, 'annotations', sample['annotation_file'])
        
        image = Image.open(img_path).convert('RGB')
        if self.transform:
            image = self.transform(image)
            
        with open(ann_path, 'r') as f:
            ann = json.load(f)
            
        tokens = self.tokenize(sample['text'])
        # Padding tokens to a fixed length (e.g., 10)
        max_len = 10
        tokens = tokens + [0] * (max_len - len(tokens))
        tokens = torch.tensor(tokens, dtype=torch.long)
        
        if 'path' in ann:
            path = torch.tensor(ann['path'], dtype=torch.float32)
            # Normalize path to [0, 1] range based on image size 128
            path = path / 128.0
        else:
            path = torch.zeros((10, 2), dtype=torch.float32)
            
        return image, tokens, path

def get_dataloader(root_dir, split='data', batch_size=32, shuffle=True, vocab=None):
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    dataset = NeuralNavigatorDataset(root_dir, split, transform, vocab)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle), dataset.vocab
