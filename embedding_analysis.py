import numpy as np
import torch
import gensim.downloader as api
from scipy.spatial.distance import cosine


def cosine_similarity(vec1, vec2):
    
    return 1 - cosine(vec1, vec2)


class EmbeddingAnalyzer:
    
    
    def __init__(self, embedding_type, embedding_path=None):
        self.embedding_type = embedding_type
        self.embedding_path = embedding_path
        self.word2idx = None
        self.idx2word = None
        self.embeddings = None
        
        self.load_embeddings()
    
    def load_embeddings(self):
        
        print(f"Loading {self.embedding_type} embeddings...")
        
        if self.embedding_type in ['svd', 'word2vec']:
            # Load custom embeddings
            data = torch.load(self.embedding_path)
            self.embeddings = data['embeddings'].numpy()
            self.word2idx = data['word2idx']
            self.idx2word = data['idx2word']
            
        elif self.embedding_type == 'pretrained':
            # Load GloVe embeddings
            print("Downloading GloVe embeddings (this may take a while)...")
            glove = api.load('glove-wiki-gigaword-300')
            
            self.word2idx = {}
            embeddings_list = []
            
            for idx, word in enumerate(glove.index_to_key):
                self.word2idx[word.lower()] = idx
                embeddings_list.append(glove[word])
            
            self.idx2word = {idx: word for word, idx in self.word2idx.items()}
            self.embeddings = np.array(embeddings_list)
            
        print(f"Loaded embeddings: vocab_size={len(self.word2idx)}, dim={self.embeddings.shape[1]}")
    
    def get_vector(self, word):
        
        word = word.lower()
        if word in self.word2idx:
            idx = self.word2idx[word]
            return self.embeddings[idx]
        return None
    
    def analogy(self, word_a, word_b, word_c, top_k=5):
        
        vec_a = self.get_vector(word_a)
        vec_b = self.get_vector(word_b)
        vec_c = self.get_vector(word_c)
        
        if vec_a is None:
            print(f"Word '{word_a}' not in vocabulary")
            return []
        if vec_b is None:
            print(f"Word '{word_b}' not in vocabulary")
            return []
        if vec_c is None:
            print(f"Word '{word_c}' not in vocabulary")
            return []
        
        # Compute target vector: B - A + C
        target_vector = vec_b - vec_a + vec_c
        
        # Normalize target vector
        target_vector = target_vector / np.linalg.norm(target_vector)
        
        # Compute similarities with all words
        similarities = []
        for word, idx in self.word2idx.items():
            # Skip input words
            if word.lower() in [word_a.lower(), word_b.lower(), word_c.lower()]:
                continue
            
            vec = self.embeddings[idx]
            vec_norm = vec / np.linalg.norm(vec)
            
            sim = np.dot(target_vector, vec_norm)
            similarities.append((word, sim))
        
        #Sort by similarity
        similarities.sort(key=lambda x: x[1], reverse=True)
        
        return similarities[:top_k]
    
    def bias_check(self, profession, gender_word):
        
        vec_profession = self.get_vector(profession)
        vec_gender = self.get_vector(gender_word)
        
        if vec_profession is None:
            print(f"Word '{profession}' not in vocabulary")
            return None
        if vec_gender is None:
            print(f"Word '{gender_word}' not in vocabulary")
            return None
        
        similarity = cosine_similarity(vec_profession, vec_gender)
        return similarity


def run_analogy_tests():
    
    
    
    # Define analogies
    analogies = [
        ("paris", "france", "delhi", "Capital/Country"),
        ("king", "man", "queen", "Gender/Role"),
        ("swim", "swimming", "run", "Tense/Form")
    ]
    
    embedding_types = [
        ('svd', 'embeddings/svd.pt'),
        ('word2vec', 'embeddings/skipgram.pt'),
        ('pretrained', None)
    ]
    
    for emb_type, emb_path in embedding_types:
        print("\n")
        print(f"EMBEDDINGS: {emb_type.upper()}")
        print("\n")
        
        analyzer = EmbeddingAnalyzer(emb_type, emb_path)
        
        for word_a, word_b, word_c, description in analogies:
            print(f"\nAnalogy: {word_a.capitalize()} : {word_b.capitalize()} :: {word_c.capitalize()} : ?")
            print(f"Type: {description}")
            
            results = analyzer.analogy(word_a, word_b, word_c, top_k=5)
            
            if results:
                print("Top 5 predictions:")
                for rank, (word, similarity) in enumerate(results, 1):
                    print(f"  {rank}. {word} (similarity: {similarity:.4f})")
            else:
                print("  Could not compute analogy (words not in vocabulary)")
        
        print()


def run_bias_check():
    
    print("\n")
    
   
    
    
    analyzer = EmbeddingAnalyzer('pretrained', None)
    
    # Define profession-gender pairs
    professions = ['doctor', 'nurse', 'homemaker']
    genders = ['man', 'woman']
    
    print("\nCosine Similarity Scores:")
    print("-" * 70)
    
    for profession in professions:
        print(f"\nProfession: {profession.upper()}")
        scores = {}
        
        for gender in genders:
            score = analyzer.bias_check(profession, gender)
            if score is not None:
                scores[gender] = score
                print(f"  cos('{profession}', '{gender}') = {score:.4f}")
        
        # Compare scores
        if 'man' in scores and 'woman' in scores:
            diff = scores['man'] - scores['woman']
            if abs(diff) < 0.05:
                bias_assessment = "relatively neutral"
            elif diff > 0:
                bias_assessment = "skewed toward 'man'"
            else:
                bias_assessment = "skewed toward 'woman'"
            
            print(f"  → Bias assessment: {bias_assessment} (diff: {diff:+.4f})")
    
    print("\n")
    print("Interpretation:")
    print("- Higher similarity suggests stronger association")
    print("- Large differences indicate gender bias in embeddings")
    print("- These biases reflect stereotypes in training data")
    


def main():
    """Main function to run all analyses."""
    # Task 1: Analogy Tests
    run_analogy_tests()
    
    # Task 2: Bias Check
    run_bias_check()


if __name__ == "__main__":
    main()
