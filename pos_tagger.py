

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import nltk
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
import gensim.downloader as api
import random

# Download necessary NLTK data
try:
    nltk.corpus.brown.tagged_sents(tagset='universal')
except LookupError:
    nltk.download('brown')
    nltk.download('universal_tagset')

# Hyperparameters
CONTEXT_WINDOW = 2  #Words on each side of target (total window = 2*2+1 = 5)
EMBEDDING_DIM = 300  #Should match embedding dimension
HIDDEN_DIM_1 = 256  #First hidden layer
HIDDEN_DIM_2 = 128  #Second hidden layer
LEARNING_RATE = 0.001
EPOCHS = 3  #Match notebook hyperparameter
BATCH_SIZE = 128
DROPOUT = 0.3
FREEZE_EMBEDDINGS = False  


class POSDataset(Dataset):
    
    def __init__(self, sentences, word2idx, tag2idx, window_size, pad_token='<PAD>'):
        
        self.word2idx = word2idx
        self.tag2idx = tag2idx
        self.window_size = window_size
        self.pad_idx = word2idx.get(pad_token, 0)
        
        self.samples = []
        self._create_samples(sentences)
    
    def _create_samples(self, sentences):
        
        for sentence in sentences:
            words = [word.lower() for word, tag in sentence]
            tags = [tag for word, tag in sentence]
            
            for i in range(len(words)):
                # Get context window
                context_indices = []
                
                for j in range(i - self.window_size, i + self.window_size + 1):
                    if j < 0 or j >= len(words):
                        # Padding for out-of-bounds
                        context_indices.append(self.pad_idx)
                    else:
                        word = words[j]
                        word_idx = self.word2idx.get(word, self.word2idx.get('<UNK>', 0))
                        context_indices.append(word_idx)
                
                tag_idx = self.tag2idx[tags[i]]
                self.samples.append((context_indices, tag_idx))
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        context, tag = self.samples[idx]
        return torch.tensor(context, dtype=torch.long), torch.tensor(tag, dtype=torch.long)


class POSTaggerMLP(nn.Module):
    """Multi-Layer Perceptron for POS tagging."""
    
    def __init__(self, vocab_size, embedding_dim, hidden_dim_1, hidden_dim_2, 
                 num_tags, window_size, dropout=0.3, pretrained_embeddings=None,
                 freeze_embeddings=False):
        
        super(POSTaggerMLP, self).__init__()
        
        # Embedding layer
        if pretrained_embeddings is not None:
            self.embedding = nn.Embedding.from_pretrained(
                pretrained_embeddings, 
                freeze=freeze_embeddings,
                padding_idx=0
            )
        else:
            self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
            nn.init.xavier_uniform_(self.embedding.weight)
        
        # Calculate input size: (2*window_size + 1) * embedding_dim
        input_dim = (2 * window_size + 1) * embedding_dim
        
        # MLP layers
        self.fc1 = nn.Linear(input_dim, hidden_dim_1)
        self.fc2 = nn.Linear(hidden_dim_1, hidden_dim_2)
        self.fc3 = nn.Linear(hidden_dim_2, num_tags)
        
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, context):
        
        # Get embeddings for all context words
        embeds = self.embedding(context)  # (batch_size, window_length, embedding_dim)
        
        # Flatten embeddings
        embeds = embeds.view(embeds.size(0), -1)  # (batch_size, window_length * embedding_dim)
        
        # Pass through MLP
        x = self.relu(self.fc1(embeds))
        x = self.dropout(x)
        x = self.relu(self.fc2(x))
        x = self.dropout(x)
        logits = self.fc3(x)
        
        return logits


class POSTagger:
    
    
    def __init__(self, embedding_type='svd', embedding_path=None, 
                 window_size=CONTEXT_WINDOW, hidden_dim_1=HIDDEN_DIM_1, 
                 hidden_dim_2=HIDDEN_DIM_2, learning_rate=LEARNING_RATE,
                 epochs=EPOCHS, batch_size=BATCH_SIZE, dropout=DROPOUT,
                 freeze_embeddings=FREEZE_EMBEDDINGS):
        
        self.embedding_type = embedding_type
        self.embedding_path = embedding_path
        self.window_size = window_size
        self.hidden_dim_1 = hidden_dim_1
        self.hidden_dim_2 = hidden_dim_2
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.batch_size = batch_size
        self.dropout = dropout
        self.freeze_embeddings = freeze_embeddings
        
        self.word2idx = None
        self.idx2word = None
        self.tag2idx = None
        self.idx2tag = None
        self.model = None
        self.embeddings = None
        self.best_model_state = None  # Store best model in memory
    
    def load_embeddings(self):
        
        print(f"Loading {self.embedding_type} embeddings...")
        
        if self.embedding_type in ['svd', 'word2vec']:
            # Load custom embeddings
            data = torch.load(self.embedding_path)
            self.embeddings = data['embeddings']
            embedding_word2idx = data['word2idx']
            
            # Add special tokens
            self.word2idx = {'<PAD>': 0, '<UNK>': 1}
            for word, idx in embedding_word2idx.items():
                self.word2idx[word] = idx + 2
            
            self.idx2word = {idx: word for word, idx in self.word2idx.items()}
            
            # Update embeddings with special tokens
            pad_embed = torch.zeros(1, self.embeddings.size(1))
            unk_embed = torch.randn(1, self.embeddings.size(1)) * 0.01
            self.embeddings = torch.cat([pad_embed, unk_embed, self.embeddings], dim=0)
            
        elif self.embedding_type == 'pretrained':
            # Load GloVe embeddings
            print("Downloading GloVe embeddings (this may take a while)...")
            glove = api.load('glove-wiki-gigaword-300')
            
            # Build vocabulary from GloVe
            self.word2idx = {'<PAD>': 0, '<UNK>': 1}
            embeddings_list = [
                np.zeros(300),  # PAD
                np.random.randn(300) * 0.01  # UNK
            ]
            
            for idx, word in enumerate(glove.index_to_key):
                self.word2idx[word.lower()] = idx + 2
                embeddings_list.append(glove[word])
            
            self.idx2word = {idx: word for word, idx in self.word2idx.items()}
            self.embeddings = torch.FloatTensor(np.array(embeddings_list))
            
        print(f"Loaded embeddings: vocab_size={len(self.word2idx)}, dim={self.embeddings.size(1)}")
    
    def prepare_data(self):
        
        print("Loading Brown corpus with universal tagset...")
        tagged_sents = list(nltk.corpus.brown.tagged_sents(tagset='universal'))
        
        # Shuffle and split
        random.seed(42)
        random.shuffle(tagged_sents)
        
        total = len(tagged_sents)
        train_size = int(0.8 * total)
        val_size = int(0.1 * total)
        
        train_sents = tagged_sents[:train_size]
        val_sents = tagged_sents[train_size:train_size + val_size]
        test_sents = tagged_sents[train_size + val_size:]
        
        print(f"Data split: train={len(train_sents)}, val={len(val_sents)}, test={len(test_sents)}")
        
        # Build tag vocabulary
        tags = set()
        for sent in tagged_sents:
            for word, tag in sent:
                tags.add(tag)
        
        self.tag2idx = {tag: idx for idx, tag in enumerate(sorted(tags))}
        self.idx2tag = {idx: tag for tag, idx in self.tag2idx.items()}
        
        print(f"Number of POS tags: {len(self.tag2idx)}")
        print(f"Tags: {list(self.tag2idx.keys())}")
        
        return train_sents, val_sents, test_sents
    
    def train(self, train_sents, val_sents):
        
        print("\n")
        print(f"Training POS Tagger with {self.embedding_type} embeddings")
        print("\n")
        print(f"Hyperparameters:")
        print(f"  - Context window size: {self.window_size}")
        print(f"  - Hidden layer 1: {self.hidden_dim_1}")
        print(f"  - Hidden layer 2: {self.hidden_dim_2}")
        print(f"  - Learning rate: {self.learning_rate}")
        print(f"  - Epochs: {self.epochs}")
        print(f"  - Batch size: {self.batch_size}")
        print(f"  - Dropout: {self.dropout}")
        print(f"  - Freeze embeddings: {self.freeze_embeddings}")
        print("\n")
        
        # Create datasets
        train_dataset = POSDataset(train_sents, self.word2idx, self.tag2idx, self.window_size)
        val_dataset = POSDataset(val_sents, self.word2idx, self.tag2idx, self.window_size)
        
        train_loader = DataLoader(train_dataset, batch_size=self.batch_size, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=self.batch_size, shuffle=False)
        
        # Initialize model
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"Using device: {device}")
        
        self.model = POSTaggerMLP(
            vocab_size=len(self.word2idx),
            embedding_dim=self.embeddings.size(1),
            hidden_dim_1=self.hidden_dim_1,
            hidden_dim_2=self.hidden_dim_2,
            num_tags=len(self.tag2idx),
            window_size=self.window_size,
            dropout=self.dropout,
            pretrained_embeddings=self.embeddings,
            freeze_embeddings=self.freeze_embeddings
        ).to(device)
        
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(self.model.parameters(), lr=self.learning_rate)
        
        # Training loop
        best_val_acc = 0
        for epoch in range(self.epochs):
            # Training
            self.model.train()
            train_loss = 0
            train_correct = 0
            train_total = 0
            
            progress_bar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{self.epochs}")
            for context, tags in progress_bar:
                context, tags = context.to(device), tags.to(device)
                
                optimizer.zero_grad()
                outputs = self.model(context)
                loss = criterion(outputs, tags)
                loss.backward()
                optimizer.step()
                
                train_loss += loss.item()
                _, predicted = torch.max(outputs, 1)
                train_total += tags.size(0)
                train_correct += (predicted == tags).sum().item()
                
                progress_bar.set_postfix({'loss': f'{loss.item():.4f}'})
            
            train_acc = train_correct / train_total
            
            # Validation
            val_acc, val_f1 = self.evaluate(val_loader, device)
            
            print(f"Epoch {epoch+1}/{self.epochs}")
            print(f"  Train Loss: {train_loss/len(train_loader):.4f}, Train Acc: {train_acc:.4f}")
            print(f"  Val Acc: {val_acc:.4f}, Val F1: {val_f1:.4f}")
            
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                # Store best model in memory (not saving to disk per assignment requirements)
                self.best_model_state = {k: v.cpu().clone() for k, v in self.model.state_dict().items()}
    
    def evaluate(self, dataloader, device):
        
        self.model.eval()
        all_preds = []
        all_labels = []
        
        with torch.no_grad():
            for context, tags in dataloader:
                context, tags = context.to(device), tags.to(device)
                outputs = self.model(context)
                _, predicted = torch.max(outputs, 1)
                
                all_preds.extend(predicted.cpu().numpy())
                all_labels.extend(tags.cpu().numpy())
        
        accuracy = accuracy_score(all_labels, all_preds)
        f1 = f1_score(all_labels, all_preds, average='macro')
        
        return accuracy, f1
    
    def test(self, test_sents):
        
        print("\n")
        print(f"Testing POS Tagger with {self.embedding_type} embeddings")
        print("\n")
        
        test_dataset = POSDataset(test_sents, self.word2idx, self.tag2idx, self.window_size)
        test_loader = DataLoader(test_dataset, batch_size=self.batch_size, shuffle=False)
        
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Load best model from memory
        if self.best_model_state is not None:
            self.model.load_state_dict(self.best_model_state)
        self.model.to(device)
        self.model.eval()
        
        all_preds = []
        all_labels = []
        
        with torch.no_grad():
            for context, tags in test_loader:
                context, tags = context.to(device), tags.to(device)
                outputs = self.model(context)
                _, predicted = torch.max(outputs, 1)
                
                all_preds.extend(predicted.cpu().numpy())
                all_labels.extend(tags.cpu().numpy())
        
        # Calculate metrics
        accuracy = accuracy_score(all_labels, all_preds)
        f1 = f1_score(all_labels, all_preds, average='macro')
        
        print(f"\nTest Results:")
        print(f"  Accuracy: {accuracy:.4f}")
        print(f"  Macro-F1: {f1:.4f}")
        
        # Confusion matrix
        cm = confusion_matrix(all_labels, all_preds)
        
        # Save confusion matrix
        plt.figure(figsize=(10, 8))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                    xticklabels=list(self.tag2idx.keys()),
                    yticklabels=list(self.tag2idx.keys()))
        plt.xlabel('Predicted')
        plt.ylabel('True')
        plt.title(f'Confusion Matrix - {self.embedding_type.upper()} Embeddings')
        plt.tight_layout()
        plt.savefig(f'confusion_matrix_{self.embedding_type}.png', dpi=300, bbox_inches='tight')
        print(f"Confusion matrix saved to confusion_matrix_{self.embedding_type}.png")
        
        # Error analysis
        self.error_analysis(test_sents, device)
        
        return accuracy, f1, cm
    
    def error_analysis(self, test_sents, device, num_examples=5):
        """Perform error analysis on test set."""
        print("\n")
        print("Error Analysis Examples")
        print("\n")
        
        self.model.eval()
        errors = []
        
        for sentence in test_sents:
            words = [word.lower() for word, tag in sentence]
            true_tags = [tag for word, tag in sentence]
            
            # Predict tags for this sentence
            pred_tags = []
            for i in range(len(words)):
                # Create context
                context = []
                for j in range(i - self.window_size, i + self.window_size + 1):
                    if j < 0 or j >= len(words):
                        context.append(self.word2idx['<PAD>'])
                    else:
                        word = words[j]
                        word_idx = self.word2idx.get(word, self.word2idx['<UNK>'])
                        context.append(word_idx)
                
                # Predict
                with torch.no_grad():
                    context_tensor = torch.tensor([context], dtype=torch.long).to(device)
                    output = self.model(context_tensor)
                    _, predicted = torch.max(output, 1)
                    pred_tag = self.idx2tag[predicted.item()]
                    pred_tags.append(pred_tag)
            
            # Find errors in this sentence
            for i in range(len(words)):
                if pred_tags[i] != true_tags[i]:
                    errors.append({
                        'sentence': ' '.join([w for w, t in sentence]),
                        'word': sentence[i][0],
                        'position': i,
                        'true_tag': true_tags[i],
                        'pred_tag': pred_tags[i],
                        'context': ' '.join([sentence[j][0] for j in range(max(0, i-2), min(len(sentence), i+3))])
                    })
            
            if len(errors) >= num_examples:
                break
        
        # Print error examples
        for idx, error in enumerate(errors[:num_examples], 1):
            print(f"\nError {idx}:")
            print(f"  Context: ...{error['context']}...")
            print(f"  Word: '{error['word']}'")
            print(f"  True tag: {error['true_tag']}")
            print(f"  Predicted tag: {error['pred_tag']}")
            print(f"  Full sentence: {error['sentence']}")
    
    def run_full_pipeline(self):
        
        # Load embeddings
        self.load_embeddings()
        
        # Prepare data
        train_sents, val_sents, test_sents = self.prepare_data()
        
        # Train
        self.train(train_sents, val_sents)
        
        # Test
        accuracy, f1, cm = self.test(test_sents)
        
        return accuracy, f1


def main():
    
    results = {}
    
    # 1. SVD Embeddings
    print("\n")
    print("TRAINING WITH SVD EMBEDDINGS")
    print("\n")
    tagger_svd = POSTagger(
        embedding_type='svd',
        embedding_path='embeddings/svd.pt',
        window_size=CONTEXT_WINDOW,
        hidden_dim_1=HIDDEN_DIM_1,
        hidden_dim_2=HIDDEN_DIM_2,
        learning_rate=LEARNING_RATE,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        dropout=DROPOUT,
        freeze_embeddings=FREEZE_EMBEDDINGS
    )
    acc_svd, f1_svd = tagger_svd.run_full_pipeline()
    results['SVD'] = {'accuracy': acc_svd, 'f1': f1_svd}
    
    # 2. Word2Vec Embeddings
    print("\n")
    print("TRAINING WITH WORD2VEC EMBEDDINGS")
    print("\n")
    tagger_w2v = POSTagger(
        embedding_type='word2vec',
        embedding_path='embeddings/skipgram.pt',  # or cbow.pt
        window_size=CONTEXT_WINDOW,
        hidden_dim_1=HIDDEN_DIM_1,
        hidden_dim_2=HIDDEN_DIM_2,
        learning_rate=LEARNING_RATE,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        dropout=DROPOUT,
        freeze_embeddings=FREEZE_EMBEDDINGS
    )
    acc_w2v, f1_w2v = tagger_w2v.run_full_pipeline()
    results['Word2Vec'] = {'accuracy': acc_w2v, 'f1': f1_w2v}
    
    # 3. Pre-trained Embeddings (GloVe)
    print("\n")
    print("TRAINING WITH PRE-TRAINED EMBEDDINGS (GloVe)")
    print("\n")
    tagger_pretrained = POSTagger(
        embedding_type='pretrained',
        embedding_path=None,  # Will download GloVe
        window_size=CONTEXT_WINDOW,
        hidden_dim_1=HIDDEN_DIM_1,
        hidden_dim_2=HIDDEN_DIM_2,
        learning_rate=LEARNING_RATE,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        dropout=DROPOUT,
        freeze_embeddings=False  # Fine-tune pre-trained embeddings
    )
    acc_pretrained, f1_pretrained = tagger_pretrained.run_full_pipeline()
    results['Pre-trained'] = {'accuracy': acc_pretrained, 'f1': f1_pretrained}
    
    # Print summary
    print("\n")
    print("FINAL RESULTS SUMMARY")
    print("\n")
    for emb_type, metrics in results.items():
        print(f"{emb_type}:")
        print(f"  Accuracy: {metrics['accuracy']:.4f}")
        print(f"  Macro-F1: {metrics['f1']:.4f}")
    print("\n")


if __name__ == "__main__":
    main()
