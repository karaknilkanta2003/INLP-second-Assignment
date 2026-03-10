
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import nltk
from collections import Counter
from tqdm import tqdm
import os
import random
import warnings
warnings.filterwarnings('ignore')

random.seed(42)
np.random.seed(42)
torch.manual_seed(42)



class SkipGramDataset(Dataset):
    
    
    def __init__(self, sentences, word2idx, word_freq, window_size, negative_samples, subsample_threshold):
        
        self.word2idx = word2idx
        self.vocab_size = len(word2idx)
        self.negative_samples = negative_samples
        
        total_words = sum(word_freq.values())
        self.subsample_prob = {}
        for word, freq in word_freq.items():
            if word in word2idx:
                freq_ratio = freq / total_words
                self.subsample_prob[word] = max(0, 1 - np.sqrt(subsample_threshold / freq_ratio))
        
        word_frequencies = np.zeros(self.vocab_size)
        for word, idx in word2idx.items():
            word_frequencies[idx] = word_freq[word]
        
        self.negative_sampling_dist = np.power(word_frequencies, 0.75)
        self.negative_sampling_dist /= np.sum(self.negative_sampling_dist)
        
        self.training_pairs = []
        self._generate_training_pairs(sentences, window_size)
        
    def _generate_training_pairs(self, sentences, window_size):
        
        for sentence in tqdm(sentences, desc="Generating training pairs"):
            words = []
            for word in sentence:
                word = word.lower()
                if word in self.word2idx:
                    if np.random.random() > self.subsample_prob.get(word, 0):
                        words.append(word)
            
            for i, target_word in enumerate(words):
                target_idx = self.word2idx[target_word]
                start = max(0, i - window_size)
                end = min(len(words), i + window_size + 1)
                
                for j in range(start, end):
                    if i != j:
                        context_word = words[j]
                        context_idx = self.word2idx[context_word]
                        self.training_pairs.append((target_idx, context_idx))
    
    def __len__(self):
        return len(self.training_pairs)
    
    def __getitem__(self, idx):
        target_idx, context_idx = self.training_pairs[idx]
        
        negative_samples = []
        while len(negative_samples) < self.negative_samples:
            neg_idx = np.random.choice(self.vocab_size, p=self.negative_sampling_dist)
            if neg_idx != context_idx:
                negative_samples.append(neg_idx)
        
        return (
            torch.tensor(target_idx, dtype=torch.long),
            torch.tensor(context_idx, dtype=torch.long),
            torch.tensor(negative_samples, dtype=torch.long)
        )


class SkipGramModel(nn.Module):
    
    
    def __init__(self, vocab_size, embedding_dim):
        
        super(SkipGramModel, self).__init__()
        self.target_embeddings = nn.Embedding(vocab_size, embedding_dim)
        self.context_embeddings = nn.Embedding(vocab_size, embedding_dim)
        
        self.target_embeddings.weight.data.uniform_(-0.5 / embedding_dim, 0.5 / embedding_dim)
        self.context_embeddings.weight.data.uniform_(-0.5 / embedding_dim, 0.5 / embedding_dim)
    
    def forward(self, target, context, negative_samples):
        
        target_embeds = self.target_embeddings(target)
        context_embeds = self.context_embeddings(context)
        negative_embeds = self.context_embeddings(negative_samples)
        
        positive_score = torch.sum(target_embeds * context_embeds, dim=1)
        positive_loss = -torch.log(torch.sigmoid(positive_score) + 1e-10)
        
        negative_scores = torch.bmm(negative_embeds, target_embeds.unsqueeze(2)).squeeze(2)
        negative_loss = -torch.sum(torch.log(torch.sigmoid(-negative_scores) + 1e-10), dim=1)
        
        loss = torch.mean(positive_loss + negative_loss)
        return loss
    
    def get_embeddings(self):
        
        return self.target_embeddings.weight.data.cpu().numpy()


def train_word2vec(sentences, embedding_dim=300, window_size=5, min_count=5,
                   negative_samples=10, learning_rate=0.001, epochs=5,
                   batch_size=512, subsample_threshold=1e-5):
    
    print("\n")
    print("Training Word2Vec (Skip-gram with Negative Sampling)")
    print("\n")
    
    word_freq = Counter()
    for sentence in sentences:
        word_freq.update([word.lower() for word in sentence])
    
    word_freq_filtered = {word: count for word, count in word_freq.items() if count >= min_count}
    word2idx = {word: idx for idx, word in enumerate(sorted(word_freq_filtered.keys()))}
    idx2word = {idx: word for word, idx in word2idx.items()}
    
    print(f"Vocabulary size: {len(word2idx)}")
    
    dataset = SkipGramDataset(
        sentences, word2idx, word_freq_filtered,
        window_size, negative_samples, subsample_threshold
    )
    
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0
    )
    
    print(f"Generated {len(dataset)} training pairs")
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\nUsing device: {device}")
    
    model = SkipGramModel(len(word2idx), embedding_dim).to(device)
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    
    print("\nTraining started...")
    for epoch in range(epochs):
        total_loss = 0
        model.train()
        
        progress_bar = tqdm(dataloader, desc=f"Epoch {epoch+1}/{epochs}")
        for batch_idx, (target, context, negative) in enumerate(progress_bar):
            target = target.to(device)
            context = context.to(device)
            negative = negative.to(device)
            
            loss = model(target, context, negative)
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            
            if batch_idx % 100 == 0:
                progress_bar.set_postfix({'loss': f'{loss.item():.4f}'})
        
        avg_loss = total_loss / len(dataloader)
        print(f"Epoch {epoch+1}/{epochs}, Average Loss: {avg_loss:.4f}")
    
    print("\n Word2Vec training complete!")
    
    embeddings = model.get_embeddings()
    
    return model, embeddings, word2idx, idx2word


def main():
    
    print("Downloading NLTK data...")
    nltk.download('brown', quiet=True)
    print("NLTK data downloaded\n")
    
    print("Loading Brown corpus...")
    sentences = list(nltk.corpus.brown.sents())
    print(f"Loaded {len(sentences)} sentences\n")
    
    model, embeddings, word2idx, idx2word = train_word2vec(
        sentences,
        embedding_dim=300,
        window_size=5,
        min_count=5,
        negative_samples=10,
        learning_rate=0.001,
        epochs=5,
        batch_size=512,
        subsample_threshold=1e-5
    )
    
    os.makedirs('embeddings', exist_ok=True)
    
    torch.save({
        'embeddings': torch.FloatTensor(embeddings),
        'word2idx': word2idx,
        'idx2word': idx2word
    }, 'embeddings/skipgram.pt')
    print("Word2Vec embeddings saved to 'embeddings/skipgram.pt'")
    
    print("\nSample word vectors:")
    test_words = ['king', 'queen', 'man', 'woman', 'computer', 'paris', 'france']
    for word in test_words:
        if word in word2idx:
            idx = word2idx[word]
            vec = embeddings[idx]
            print(f"{word:10s}: {vec[:5]} (dim={len(vec)})")
        else:
            print(f"{word:10s}: NOT IN VOCABULARY")
    
    print("\n" + "="*60)
    print("Word2Vec Training Complete!")
    print("="*60)


if __name__ == "__main__":
    main()
