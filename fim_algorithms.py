import pandas as pd
import numpy as np
from mlxtend.preprocessing import TransactionEncoder
from mlxtend.frequent_patterns import apriori, fpgrowth
import time
from collections import defaultdict
import warnings
warnings.filterwarnings('ignore')

class FIMAlgorithms:
    def __init__(self):
        self.transactions = []
        self.te = TransactionEncoder()
        self.te_array = None
        self.df = None
        self.frequent_itemsets = None
        self.algorithm_used = None
        self.execution_time = 0
        
    def set_transactions(self, transactions):
        """Set transactions for mining"""
        self.transactions = transactions
        print(f"Preparing {len(transactions)} transactions for mining...")
        
        if len(transactions) == 0:
            raise ValueError("No transactions available for mining!")
        
        # Encode transactions
        self.te_array = self.te.fit(transactions).transform(transactions)
        self.df = pd.DataFrame(self.te_array, columns=self.te.columns_)
        self.df = self.df.astype(bool)
        
        print(f"✓ Encoded {len(transactions)} transactions with {len(self.te.columns_)} unique items")
        
        # Show some item statistics
        item_counts = self.df.sum().sort_values(ascending=False)
        print(f"✓ Most frequent items:")
        for i, (item, count) in enumerate(item_counts.head(5).items()):
            support = count / len(transactions)
            print(f"    {item}: {count} occurrences ({support:.3f} support)")
    
    def mine_frequent_itemsets(self, algorithm='fpgrowth', min_support=0.1, max_len=3):
        """
        Mine frequent itemsets with better defaults
        """
        print(f"\nMining frequent itemsets with {algorithm}...")
        print(f"Parameters: min_support={min_support}, max_len={max_len}")
        print(f"Transactions: {len(self.transactions)}")
        
        if len(self.transactions) < 10:
            print("⚠️ Very few transactions - consider using sample data")
        
        start_time = time.time()
        
        try:
            if algorithm == 'apriori':
                self.frequent_itemsets = apriori(
                    self.df, 
                    min_support=min_support, 
                    use_colnames=True, 
                    max_len=max_len,
                    low_memory=True
                )
                self.algorithm_used = 'Apriori'
            else:  # fpgrowth
                self.frequent_itemsets = fpgrowth(
                    self.df, 
                    min_support=min_support, 
                    use_colnames=True,
                    max_len=max_len
                )
                self.algorithm_used = 'FP-Growth'
            
            # Sort by support
            self.frequent_itemsets = self.frequent_itemsets.sort_values('support', ascending=False)
            
            self.execution_time = time.time() - start_time
            
            print(f"✓ Mining completed in {self.execution_time:.2f} seconds")
            print(f"✓ Found {len(self.frequent_itemsets)} frequent itemsets")
            
            if len(self.frequent_itemsets) > 0:
                self.frequent_itemsets['itemset_size'] = self.frequent_itemsets['itemsets'].apply(len)
                size_counts = self.frequent_itemsets['itemset_size'].value_counts().sort_index()
                print("Itemset size distribution:")
                for size, count in size_counts.items():
                    print(f"  Size {size}: {count} itemsets")
                
                # Show top 3 itemsets
                print("\nTop 3 frequent itemsets:")
                top_3 = self.frequent_itemsets.head(3)
                for i, (_, row) in enumerate(top_3.iterrows(), 1):
                    items = list(row['itemsets'])
                    print(f"  {i}. {items} (support: {row['support']:.3f})")
            else:
                print("❌ No frequent itemsets found!")
                print("   Try decreasing min_support or checking your data")
            
            return self.frequent_itemsets, self.execution_time
            
        except Exception as e:
            print(f"❌ Mining failed: {str(e)}")
            # Try with more conservative parameters
            print("Trying with adjusted parameters...")
            try:
                self.frequent_itemsets = fpgrowth(
                    self.df, 
                    min_support=0.05,  # Lower support
                    use_colnames=True,
                    max_len=2          # Smaller itemsets
                )
                self.algorithm_used = 'FP-Growth (Adjusted)'
                self.frequent_itemsets = self.frequent_itemsets.sort_values('support', ascending=False)
                print(f"✓ Found {len(self.frequent_itemsets)} itemsets with adjusted parameters")
                return self.frequent_itemsets, self.execution_time
            except Exception as e2:
                print(f"❌ Still failing: {e2}")
                raise
    
    def get_frequent_itemsets(self):
        return self.frequent_itemsets
    
    def get_itemset_statistics(self):
        """Get statistics about mined itemsets"""
        if self.frequent_itemsets is None or len(self.frequent_itemsets) == 0:
            return {'has_itemsets': False}
        
        stats = {
            'has_itemsets': True,
            'algorithm_used': self.algorithm_used,
            'execution_time': self.execution_time,
            'total_itemsets': len(self.frequent_itemsets),
            'max_support': self.frequent_itemsets['support'].max(),
            'min_support': self.frequent_itemsets['support'].min(),
            'avg_support': self.frequent_itemsets['support'].mean(),
        }
        
        if 'itemset_size' in self.frequent_itemsets.columns:
            itemset_sizes = self.frequent_itemsets['itemset_size'].value_counts().sort_index()
            stats['itemset_sizes'] = itemset_sizes.to_dict()
        
        return stats
    
    def get_top_itemsets(self, n=10):
        """Get top N frequent itemsets"""
        if self.frequent_itemsets is None or len(self.frequent_itemsets) == 0:
            return []
        
        top_n = self.frequent_itemsets.head(n)
        return [
            {
                'itemset': list(itemset),
                'support': support,
                'size': len(itemset)
            }
            for itemset, support in zip(top_n['itemsets'], top_n['support'])
        ]