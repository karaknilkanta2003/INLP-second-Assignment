

import numpy as np
import torch
import nltk
from collections import Counter
from scipy.sparse import lil_matrix
from scipy.sparse.linalg import svds
from tqdm import tqdm
import warnings
import os
warnings.filterwarnings('ignore')

np.random.seed(42)
torch.manual_seed(42)


class SVDEmbeddings:
    
    def __init__(self, window_size=5, embedding_dim=300, min_count=5, use_ppmi=True):
        self.window_size = window_size
        self.embedding_dim = embedding_dim
        self.min_count = min_count
        self.use_ppmi = use_ppmi
        self.word2idx = {}
        self.idx2word = {}
        self.embeddings = None
        
    def build_vocabulary(self, sentences):
        word_freq = Counter()
        for sentence in sentences:
            word_freq.update([word.lower() for word in sentence])
        
        vocab = {word for word, count in word_freq.items() if count >= self.min_count}
        self.word2idx = {word: idx for idx, word in enumerate(sorted(vocab))}
        self.idx2word = {idx: word for word, idx in self.word2idx.items()}
        return len(self.word2idx)
    
    def build_cooccurrence_matrix(self, sentences):
        vocab_size = len(self.word2idx)
        cooccur_matrix = lil_matrix((vocab_size, vocab_size), dtype=np.float64)
        
        for sent_idx, sentence in enumerate(tqdm(sentences, desc="Building co-occurrence matrix")):
            words = [word.lower() for word in sentence if word.lower() in self.word2idx]
            
            for i, target_word in enumerate(words):
                target_idx = self.word2idx[target_word]
                start = max(0, i - self.window_size)
                end = min(len(words), i + self.window_size + 1)
                
                for j in range(start, end):
                    if i != j:
                        context_word = words[j]
                        context_idx = self.word2idx[context_word]
                        distance = abs(i - j)
                        weight = 1.0 / distance
                        cooccur_matrix[target_idx, context_idx] += weight
        
        return cooccur_matrix.tocsr()
    
    def apply_ppmi(self, cooccur_matrix):
        print("Applying PPMI weighting...")
        cooccur_dense = cooccur_matrix.toarray()
        word_counts = np.sum(cooccur_dense, axis=1, keepdims=True)
        context_counts = np.sum(cooccur_dense, axis=0, keepdims=True)
        total_count = np.sum(cooccur_dense)
        
        word_counts = np.maximum(word_counts, 1e-10)
        context_counts = np.maximum(context_counts, 1e-10)
        
        expected = (word_counts @ context_counts) / total_count
        pmi = np.log(np.maximum(cooccur_dense / expected, 1e-10))
        ppmi = np.maximum(pmi, 0)
        return ppmi
    
    def apply_svd(self, matrix):
        print(f"Applying SVD to reduce to {self.embedding_dim} dimensions...")
        u, s, vt = svds(matrix, k=self.embedding_dim)
        embeddings = u @ np.diag(s)
        return embeddings
    
    def train(self, sentences):
       
        print("Training SVD-based Word Embeddings")
        print("\n")
        print(f"Vocabulary building...")
        vocab_size = self.build_vocabulary(sentences)
        print(f"Vocabulary size: {vocab_size}")
        
        cooccur_matrix = self.build_cooccurrence_matrix(sentences)
        print(f" Co-occurrence matrix built")
        
        if self.use_ppmi:
            matrix = self.apply_ppmi(cooccur_matrix)
            print(f" PPMI applied")
        else:
            matrix = cooccur_matrix.toarray()
        
        self.embeddings = self.apply_svd(matrix)
        print(f" SVD complete - Embeddings shape: {self.embeddings.shape}")
        return self.embeddings
    
    def get_vector(self, word):
        word = word.lower()
        if word in self.word2idx:
            idx = self.word2idx[word]
            return self.embeddings[idx]
        return None
    
    def save(self, filepath):
        torch.save({
            'embeddings': torch.FloatTensor(self.embeddings),
            'word2idx': self.word2idx,
            'idx2word': self.idx2word
        }, filepath)
        print(f"✓ SVD embeddings saved to '{filepath}'")


def main():
    print("Downloading NLTK data...")
    nltk.download('brown', quiet=True)
    print("✓ NLTK data downloaded\n")
    
    print("Loading Brown corpus...")
    sentences = list(nltk.corpus.brown.sents())
    print(f"Loaded {len(sentences)} sentences")
    
    
    svd_model = SVDEmbeddings(
        window_size=5,
        embedding_dim=300,
        min_count=5,
        use_ppmi=True
    )
    svd_embeddings = svd_model.train(sentences)
    
    os.makedirs('embeddings', exist_ok=True)
    
    svd_model.save('embeddings/svd.pt')
    
    print("\nSample word vectors:")
    test_words = ['king', 'queen', 'man', 'woman', 'computer', 'paris', 'france']
    for word in test_words:
        vec = svd_model.get_vector(word)
        if vec is not None:
            print(f"{word:10s}: {vec[:5]} (dim={len(vec)})")
        else:
            print(f"{word:10s}: NOT IN VOCABULARY")
    
    print("\n" + "="*60)
    print("SVD Embeddings Training Complete!")
    print("="*60)


if __name__ == "__main__":
    main()
