import pandas as pd
import numpy as np
from collections import defaultdict, Counter
import os
import tempfile
import shutil
import zipfile
from tqdm import tqdm
import warnings
import random
import re

# NLTK with error handling
try:
    import nltk
    from nltk.corpus import stopwords
    from nltk.tokenize import word_tokenize
    
    # Download NLTK data if not available
    try:
        nltk.data.find('tokenizers/punkt')
    except LookupError:
        print("Downloading NLTK punkt tokenizer...")
        nltk.download('punkt', quiet=True)
    
    try:
        nltk.data.find('corpora/stopwords')
    except LookupError:
        print("Downloading NLTK stopwords...")
        nltk.download('stopwords', quiet=True)
        
    NLTK_AVAILABLE = True
except ImportError:
    print("NLTK not available. Using simple keyword extraction.")
    NLTK_AVAILABLE = False

warnings.filterwarnings('ignore')

class DataProcessor:
    def __init__(self):
        self.dataset_path = None
        self.articles_df = None
        self.behaviors_df = None
        self.transactions = []
        self.keywords_dict = {}
        
    def load_mind_dataset(self, base_path=".", sample_size=0.3):
        """
        Load MIND dataset with sampling for memory efficiency
        """
        possible_paths = [
            "MINDsmall_train",
            "./MINDsmall_train",
            "../MINDsmall_train",
            "MIND-dataset/MINDsmall_train",
            "./MIND-dataset/MINDsmall_train"
        ]
        
        data_path = None
        for path in possible_paths:
            if os.path.exists(path):
                data_path = path
                break
        
        if data_path is None:
            zip_paths = [
                "MINDsmall_train.zip",
                "./MINDsmall_train.zip",
                "MIND-dataset/MINDsmall_train.zip"
            ]
            for zip_path in zip_paths:
                if os.path.exists(zip_path):
                    print(f"Found zip file: {zip_path}")
                    extract_path = "MINDsmall_train"
                    print("Extracting dataset...")
                    with zipfile.ZipFile(zip_path, 'r') as zip_ref:
                        zip_ref.extractall(extract_path)
                    data_path = extract_path
                    break
        
        if data_path is None:
            raise FileNotFoundError("MIND dataset not found")
        
        self.dataset_path = data_path
        print(f"Loading MIND dataset from: {data_path}")
        print(f"Using {sample_size*100}% sample for memory efficiency")
        
        self._load_articles(data_path)
        self._load_behaviors_sampled(data_path, sample_size=sample_size)
        self._create_transactions_sampled(sample_size=sample_size)
        self._extract_keywords()
        
        return True

    def _load_articles(self, data_path):
        """Load articles data from news.tsv"""
        articles_file = os.path.join(data_path, 'news.tsv')
        
        if not os.path.exists(articles_file):
            raise FileNotFoundError(f"News file not found in {data_path}")
        
        print("Loading articles...")
        
        columns = [
            'article_id', 'category', 'subcategory', 'title', 
            'abstract', 'url', 'title_entities', 'abstract_entities'
        ]
        
        try:
            self.articles_df = pd.read_csv(
                articles_file, 
                sep='\t', 
                names=columns, 
                header=None,
                quoting=3,
                na_filter=False
            )
            print(f"✓ Loaded {len(self.articles_df)} articles")
            
        except Exception as e:
            print(f"Error loading articles: {e}")

    def _load_behaviors_sampled(self, data_path, sample_size=0.3):
        """Load sampled user behaviors data"""
        behaviors_file = os.path.join(data_path, 'behaviors.tsv')
        
        if not os.path.exists(behaviors_file):
            raise FileNotFoundError(f"Behaviors file not found in {data_path}")
        
        print(f"Loading {sample_size*100}% sample of user behaviors...")
        
        columns = ['impression_id', 'user_id', 'time', 'history', 'impressions']
        
        # First, count total lines to determine sampling
        with open(behaviors_file, 'r', encoding='utf-8') as f:
            total_lines = sum(1 for _ in f)
        
        print(f"Total behaviors: {total_lines}")
        
        # Sample rows
        sampled_rows = []
        target_rows = int(total_lines * sample_size)
        
        with open(behaviors_file, 'r', encoding='utf-8') as f:
            for i, line in enumerate(tqdm(f, total=total_lines, desc="Sampling behaviors")):
                if random.random() <= sample_size and len(sampled_rows) < target_rows:
                    sampled_rows.append(line.strip())
        
        # Convert to DataFrame
        self.behaviors_df = pd.DataFrame([line.split('\t') for line in sampled_rows], columns=columns)
        print(f"✓ Sampled {len(self.behaviors_df)} user behaviors")

    def _create_transactions_sampled(self, sample_size=0.3):
        """Create transactions with aggressive filtering"""
        print("Creating optimized transactions...")
        
        self.transactions = []
        
        if self.behaviors_df is None or self.behaviors_df.empty:
            print("No behaviors data available")
            return
        
        # Step 1: Calculate item frequencies
        item_frequencies = defaultdict(int)
        valid_histories = []
        
        for history in self.behaviors_df['history']:
            if not history or history == '':
                continue
                
            clicked_articles = str(history).strip().split()
            if len(clicked_articles) >= 2:
                valid_histories.append(clicked_articles)
                for item in clicked_articles:
                    item_frequencies[item] += 1
        
        print(f"Found {len(valid_histories)} valid user histories")
        print(f"Total unique items: {len(item_frequencies)}")
        
        # Step 2: Keep only top N most frequent items
        top_n = 2000
        sorted_items = sorted(item_frequencies.items(), key=lambda x: x[1], reverse=True)
        top_items = {item for item, count in sorted_items[:top_n]}
        
        print(f"Keeping top {len(top_items)} most frequent items")
        
        # Step 3: Filter transactions to only include top items
        for history in valid_histories:
            filtered_history = [item for item in history if item in top_items]
            if len(filtered_history) >= 2:
                self.transactions.append(filtered_history)
        
        print(f"✓ Created {len(self.transactions)} optimized transactions")
        print(f"✓ Average transaction length: {np.mean([len(t) for t in self.transactions]):.2f}")

    def _simple_keyword_extraction(self, text):
        """Simple keyword extraction without NLTK"""
        # Basic text cleaning
        text = re.sub(r'[^\w\s]', ' ', text.lower())
        words = text.split()
        
        # Simple stop words list
        stop_words = {
            'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 'of', 
            'with', 'by', 'as', 'is', 'are', 'was', 'were', 'be', 'been', 'being',
            'have', 'has', 'had', 'do', 'does', 'did', 'will', 'would', 'could',
            'should', 'may', 'might', 'must', 'can', 'it', 'its', 'they', 'them',
            'their', 'this', 'that', 'these', 'those', 'i', 'you', 'he', 'she',
            'we', 'us', 'our', 'what', 'which', 'who', 'whom', 'where', 'when',
            'why', 'how', 'all', 'any', 'both', 'each', 'few', 'more', 'most',
            'other', 'some', 'such', 'no', 'nor', 'not', 'only', 'own', 'same',
            'so', 'than', 'too', 'very', 'just', 'now'
        }
        
        # Filter words
        keywords = [word for word in words if word.isalpha() and word not in stop_words and len(word) > 2]
        
        # Get most frequent keywords
        keyword_counts = Counter(keywords)
        return [word for word, count in keyword_counts.most_common(10)]

    def _extract_keywords(self):
        """Extract keywords from article titles and abstracts"""
        print("Extracting keywords from articles...")
        
        if self.articles_df is None:
            return
        
        # Combine title and abstract for keyword extraction
        self.articles_df['text'] = self.articles_df['title'] + ' ' + self.articles_df['abstract']
        
        if NLTK_AVAILABLE:
            try:
                stop_words = set(stopwords.words('english'))
                
                for _, article in self.articles_df.iterrows():
                    article_id = article['article_id']
                    text = article['text']
                    
                    # Use NLTK for keyword extraction
                    words = word_tokenize(text.lower())
                    keywords = [word for word in words if word.isalpha() and word not in stop_words and len(word) > 2]
                    
                    # Get most frequent keywords
                    keyword_counts = Counter(keywords)
                    top_keywords = [word for word, count in keyword_counts.most_common(10)]
                    
                    self.keywords_dict[article_id] = top_keywords
                
                print(f"✓ Extracted keywords for {len(self.keywords_dict)} articles using NLTK")
                
            except Exception as e:
                print(f"NLTK keyword extraction failed: {e}")
                print("Falling back to simple keyword extraction...")
                self._extract_keywords_simple()
        else:
            print("Using simple keyword extraction (NLTK not available)")
            self._extract_keywords_simple()

    def _extract_keywords_simple(self):
        """Extract keywords using simple method"""
        for _, article in self.articles_df.iterrows():
            article_id = article['article_id']
            text = article['text']
            
            keywords = self._simple_keyword_extraction(text)
            self.keywords_dict[article_id] = keywords
        
        print(f"✓ Extracted keywords for {len(self.keywords_dict)} articles using simple method")

    def get_transactions(self):
        return self.transactions
    
    def get_article_info(self, article_ids):
        """Get article information for given IDs"""
        if self.articles_df is not None:
            result = self.articles_df[self.articles_df['article_id'].isin(article_ids)]
            return result[['article_id', 'category', 'title', 'abstract']]
        return None
    
    def get_article_keywords(self, article_id):
        """Get keywords for a specific article"""
        return self.keywords_dict.get(article_id, [])
    
    def get_popular_keywords(self, top_n=20):
        """Get most popular keywords across all articles"""
        all_keywords = []
        for keywords in self.keywords_dict.values():
            all_keywords.extend(keywords)
        
        keyword_counts = Counter(all_keywords)
        return keyword_counts.most_common(top_n)
    
    def get_articles_by_keyword(self, keyword):
        """Get articles that contain a specific keyword"""
        matching_articles = []
        for article_id, keywords in self.keywords_dict.items():
            if keyword in keywords:
                article_info = self.articles_df[self.articles_df['article_id'] == article_id].iloc[0]
                matching_articles.append({
                    'article_id': article_id,
                    'title': article_info['title'],
                    'category': article_info['category'],
                    'keywords': keywords
                })
        return matching_articles

    def get_dataset_stats(self):
        """Get dataset statistics"""
        stats = {}
        
        if self.articles_df is not None:
            stats['total_articles'] = len(self.articles_df)
            stats['categories'] = self.articles_df['category'].nunique()
            stats['category_distribution'] = self.articles_df['category'].value_counts().head(10).to_dict()
        
        if self.behaviors_df is not None:
            stats['sampled_behaviors'] = len(self.behaviors_df)
        
        if self.transactions:
            stats['transactions'] = len(self.transactions)
            stats['unique_items'] = len(set(item for transaction in self.transactions for item in transaction))
            stats['avg_transaction_length'] = round(np.mean([len(t) for t in self.transactions]), 2)
        
        stats['articles_with_keywords'] = len(self.keywords_dict)
        
        return stats
    
    def get_sample_articles(self, n=5):
        """Get sample articles for display"""
        if self.articles_df is not None:
            return self.articles_df[['article_id', 'category', 'title']].head(n)
        return None