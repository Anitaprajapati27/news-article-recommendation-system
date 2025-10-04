import pandas as pd
import numpy as np
from collections import defaultdict, Counter
import time
import warnings
from mlxtend.preprocessing import TransactionEncoder
from mlxtend.frequent_patterns import apriori, fpgrowth, association_rules

warnings.filterwarnings('ignore')

class FrequentItemsetMiner:
    def __init__(self):
        self.transactions = []
        self.frequent_itemsets = None
        self.association_rules = None
        self.te = TransactionEncoder()
        self.te_array = None
        self.df = None
        self.item_support = None
        
    def set_transactions(self, transactions, use_mlxtend=True):
        """Set transactions and prepare for mining"""
        self.transactions = transactions
        print(f"Processing {len(transactions)} transactions...")
        
        if use_mlxtend and len(transactions) <= 10000:
            # Use mlxtend for smaller datasets
            self._encode_with_mlxtend()
        else:
            # Use manual methods for larger datasets
            self._compute_item_supports()
    
    def _encode_with_mlxtend(self):
        """Encode transactions using mlxtend (for smaller datasets)"""
        print("Encoding transactions with mlxtend...")
        self.te_array = self.te.fit(self.transactions).transform(self.transactions)
        self.df = pd.DataFrame(self.te_array, columns=self.te.columns_)
        self.df = self.df.astype(bool)
        print(f"Encoded {len(self.transactions)} transactions with {len(self.te.columns_)} items")
    
    def _compute_item_supports(self):
        """Compute support for each individual item"""
        item_counts = Counter()
        for transaction in self.transactions:
            for item in transaction:
                item_counts[item] += 1
        
        total_transactions = len(self.transactions)
        self.item_support = {item: count/total_transactions 
                           for item, count in item_counts.items()}
        
        print(f"Computed supports for {len(self.item_support)} items")
    
    def mine_frequent_itemsets(self, algorithm='fpgrowth', min_support=0.1, max_len=3, use_mlxtend=True):
        """Mine frequent itemsets using specified algorithm"""
        print(f"Mining with {algorithm}, min_support={min_support}, max_len={max_len}...")
        start_time = time.time()
        
        if use_mlxtend and hasattr(self, 'df') and self.df is not None:
            # Use mlxtend implementation
            return self._mine_with_mlxtend(algorithm, min_support, max_len, start_time)
        else:
            # Use manual implementation
            return self._mine_manual(algorithm, min_support, max_len, start_time)
    
    def _mine_with_mlxtend(self, algorithm, min_support, max_len, start_time):
        """Mine using mlxtend library"""
        try:
            if algorithm == 'apriori':
                self.frequent_itemsets = apriori(
                    self.df, 
                    min_support=min_support, 
                    use_colnames=True, 
                    max_len=max_len
                )
            else:  # fpgrowth
                self.frequent_itemsets = fpgrowth(
                    self.df, 
                    min_support=min_support, 
                    use_colnames=True,
                    max_len=max_len
                )
            
            self.frequent_itemsets = self.frequent_itemsets.sort_values('support', ascending=False)
            
            execution_time = time.time() - start_time
            print(f"✓ Found {len(self.frequent_itemsets)} itemsets in {execution_time:.2f}s")
            
            return self.frequent_itemsets, execution_time
            
        except MemoryError:
            print("Memory error with mlxtend, falling back to manual method...")
            return self._mine_manual('manual', min_support, max_len, start_time)
    
    def _mine_manual(self, algorithm, min_support, max_len, start_time):
        """Mine using manual implementation"""
        min_count = int(min_support * len(self.transactions))
        
        if algorithm == 'apriori':
            itemsets = self._mine_apriori_style(min_count, max_len)
        else:
            itemsets = self._mine_fpgrowth_style(min_count, max_len)
        
        # Convert to DataFrame
        itemset_list = []
        for itemset, count in itemsets.items():
            support = count / len(self.transactions)
            if support >= min_support:
                itemset_list.append({
                    'itemsets': frozenset(itemset),
                    'support': support
                })
        
        self.frequent_itemsets = pd.DataFrame(itemset_list)
        self.frequent_itemsets = self.frequent_itemsets.sort_values('support', ascending=False)
        
        execution_time = time.time() - start_time
        print(f"✓ Found {len(self.frequent_itemsets)} itemsets in {execution_time:.2f}s")
        
        return self.frequent_itemsets, execution_time
    
    def _mine_apriori_style(self, min_count, max_len):
        """Apriori-style algorithm"""
        print("Using Apriori-style algorithm...")
        
        # Level 1: frequent items
        frequent_items = [frozenset([item]) for item, support in self.item_support.items() 
                         if support * len(self.transactions) >= min_count]
        
        all_frequent = {}
        
        # Add single items
        for item_set in frequent_items:
            count = self._count_occurrences(item_set)
            all_frequent[item_set] = count
        
        # Generate larger itemsets
        current_level = frequent_items
        for length in range(2, max_len + 1):
            print(f"  Mining itemsets of length {length}...")
            next_level = []
            
            # Generate candidates
            for i in range(len(current_level)):
                for j in range(i + 1, len(current_level)):
                    candidate = current_level[i].union(current_level[j])
                    if len(candidate) == length:
                        next_level.append(candidate)
            
            # Remove duplicates
            next_level = list(set(next_level))
            
            # Count support for candidates
            current_level = []
            for candidate in next_level:
                count = self._count_occurrences(candidate)
                if count >= min_count:
                    all_frequent[candidate] = count
                    current_level.append(candidate)
            
            if not current_level:
                break
        
        return all_frequent
    
    def _mine_fpgrowth_style(self, min_count, max_len):
        """FP-Growth style algorithm"""
        print("Using FP-Growth style algorithm...")
        
        # Build item frequency
        item_freq = Counter()
        for transaction in self.transactions:
            for item in transaction:
                item_freq[item] += 1
        
        # Sort items by frequency
        sorted_items = [item for item, count in item_freq.most_common() 
                       if count >= min_count]
        
        all_frequent = {}
        
        # Add single items
        for item in sorted_items:
            all_frequent[frozenset([item])] = item_freq[item]
        
        # Mine pairs and triplets
        for length in range(2, min(4, max_len + 1)):
            print(f"  Mining itemsets of length {length}...")
            
            if length == 2:
                # Mine pairs
                for i in range(len(sorted_items)):
                    for j in range(i + 1, len(sorted_items)):
                        pair = frozenset([sorted_items[i], sorted_items[j]])
                        count = self._count_occurrences(pair)
                        if count >= min_count:
                            all_frequent[pair] = count
            elif length == 3:
                # Mine triplets from frequent pairs
                frequent_pairs = [itemset for itemset in all_frequent.keys() if len(itemset) == 2]
                for i in range(len(frequent_pairs)):
                    for j in range(i + 1, len(frequent_pairs)):
                        triplet = frequent_pairs[i].union(frequent_pairs[j])
                        if len(triplet) == 3:
                            count = self._count_occurrences(triplet)
                            if count >= min_count:
                                all_frequent[triplet] = count
        
        return all_frequent
    
    def _count_occurrences(self, itemset):
        """Count how many transactions contain all items in the itemset"""
        count = 0
        for transaction in self.transactions:
            if itemset.issubset(set(transaction)):
                count += 1
        return count
    
    def generate_association_rules(self, min_confidence=0.5, min_lift=1.0, use_mlxtend=True):
        """Generate association rules from frequent itemsets"""
        if self.frequent_itemsets is None or len(self.frequent_itemsets) == 0:
            print("No frequent itemsets found.")
            return None
        
        print("Generating association rules...")
        start_time = time.time()
        
        if use_mlxtend and hasattr(self, 'df') and self.df is not None:
            rules = self._generate_rules_mlxtend(min_confidence)
        else:
            rules = self._generate_rules_manual(min_confidence, min_lift)
        
        if rules is not None and len(rules) > 0:
            self.association_rules = rules
            execution_time = time.time() - start_time
            print(f"✓ Generated {len(rules)} rules in {execution_time:.2f}s")
        else:
            print("No association rules found with current parameters")
        
        return self.association_rules
    
    def _generate_rules_mlxtend(self, min_confidence):
        """Generate rules using mlxtend"""
        try:
            rules = association_rules(
                self.frequent_itemsets, 
                metric="confidence", 
                min_threshold=min_confidence
            )
            return rules
        except:
            print("mlxtend rule generation failed, using manual method...")
            return self._generate_rules_manual(min_confidence, 1.0)
    
    def _generate_rules_manual(self, min_confidence, min_lift):
        """Generate rules manually"""
        rules = []
        
        for _, row in self.frequent_itemsets.iterrows():
            itemset = row['itemsets']
            support = row['support']
            
            if len(itemset) < 2:
                continue
            
            # Generate all possible rules from this itemset
            items = list(itemset)
            for i in range(len(items)):
                for j in range(len(items)):
                    if i != j:
                        antecedent = frozenset([items[i]])
                        consequent = frozenset([items[j]])
                        
                        # Calculate confidence
                        antecedent_support = self.item_support.get(items[i], 0)
                        if antecedent_support > 0:
                            confidence = support / antecedent_support
                            
                            # Calculate lift
                            consequent_support = self.item_support.get(items[j], 0)
                            if consequent_support > 0:
                                lift = support / (antecedent_support * consequent_support)
                                
                                if confidence >= min_confidence and lift >= min_lift:
                                    rules.append({
                                        'antecedents': antecedent,
                                        'consequents': consequent,
                                        'confidence': confidence,
                                        'lift': lift,
                                        'support': support
                                    })
        
        if rules:
            return pd.DataFrame(rules)
        return None
    
    def get_recommendations(self, input_items, max_recommendations=5):
        """Get recommendations based on association rules"""
        if self.association_rules is None or len(self.association_rules) == 0:
            return []
        
        recommendations = []
        input_set = set(input_items)
        
        for _, rule in self.association_rules.iterrows():
            antecedents = set(rule['antecedents'])
            consequents = set(rule['consequents'])
            
            if antecedents.issubset(input_set):
                new_items = consequents - input_set
                for item in new_items:
                    recommendations.append({
                        'item': item,
                        'confidence': rule['confidence'],
                        'lift': rule['lift'],
                        'support': rule['support']
                    })
        
        # Remove duplicates and sort
        seen = set()
        unique_recs = []
        for rec in recommendations:
            if rec['item'] not in seen:
                seen.add(rec['item'])
                unique_recs.append(rec)
        
        unique_recs.sort(key=lambda x: x['confidence'], reverse=True)
        return unique_recs[:max_recommendations]
    
    def get_itemset_statistics(self):
        """Get statistics about mined itemsets"""
        if self.frequent_itemsets is None:
            return {}
        
        stats = {
            'total_itemsets': len(self.frequent_itemsets),
            'max_support': self.frequent_itemsets['support'].max(),
            'min_support': self.frequent_itemsets['support'].min(),
            'avg_support': self.frequent_itemsets['support'].mean(),
        }
        
        # Itemset sizes
        self.frequent_itemsets['itemset_size'] = self.frequent_itemsets['itemsets'].apply(len)
        itemset_sizes = self.frequent_itemsets['itemset_size'].value_counts().sort_index()
        stats['itemset_sizes'] = itemset_sizes.to_dict()
        
        return stats