import pandas as pd
from mlxtend.frequent_patterns import association_rules
import time
from collections import defaultdict
import warnings
warnings.filterwarnings('ignore')
import numpy as np

class AssociationRules:
    def __init__(self):
        self.frequent_itemsets = None
        self.rules = None
        self.execution_time = 0
        
    def set_frequent_itemsets(self, frequent_itemsets):
        """Set frequent itemsets for rule generation"""
        self.frequent_itemsets = frequent_itemsets
    
    def generate_rules(self, min_confidence=0.5, min_lift=1.0, metric='confidence'):
        """
        Generate association rules from frequent itemsets
        
        Parameters:
        - min_confidence: minimum confidence threshold
        - min_lift: minimum lift threshold
        - metric: metric to use for rule generation
        """
        if self.frequent_itemsets is None or len(self.frequent_itemsets) == 0:
            print("No frequent itemsets available. Please run mining first.")
            return None
        
        print(f"Generating association rules (min_confidence={min_confidence}, min_lift={min_lift})...")
        
        start_time = time.time()
        
        try:
            # Generate association rules
            self.rules = association_rules(
                self.frequent_itemsets, 
                metric=metric, 
                min_threshold=min_confidence
            )
            
            # Filter by lift
            if min_lift > 0:
                self.rules = self.rules[self.rules['lift'] >= min_lift]
            
            # Sort by confidence
            self.rules = self.rules.sort_values('confidence', ascending=False)
            
            self.execution_time = time.time() - start_time
            
            print(f"✓ Rule generation completed in {self.execution_time:.2f} seconds")
            print(f"✓ Generated {len(self.rules)} association rules")
            
            # Show rule statistics
            if len(self.rules) > 0:
                print(f"✓ Confidence range: {self.rules['confidence'].min():.3f} - {self.rules['confidence'].max():.3f}")
                print(f"✓ Lift range: {self.rules['lift'].min():.3f} - {self.rules['lift'].max():.3f}")
                print(f"✓ Support range: {self.rules['support'].min():.3f} - {self.rules['support'].max():.3f}")
            
            return self.rules
            
        except Exception as e:
            print(f"❌ Rule generation failed: {str(e)}")
            return None
    
    def get_recommendations(self, input_items, max_recommendations=5):
        """
        Get recommendations based on association rules
        
        Parameters:
        - input_items: list of article IDs the user has read
        - max_recommendations: maximum number of recommendations to return
        """
        if self.rules is None or len(self.rules) == 0:
            print("No association rules available. Please generate rules first.")
            return []
        
        recommendations = []
        input_set = set(input_items)
        
        print(f"Finding recommendations for: {input_items}")
        
        for _, rule in self.rules.iterrows():
            antecedents = set(rule['antecedents'])
            consequents = set(rule['consequents'])
            
            # Check if antecedents are subset of input items
            if antecedents.issubset(input_set):
                # Get items in consequents that are not in input
                new_recommendations = consequents - input_set
                for item in new_recommendations:
                    recommendations.append({
                        'item': item,
                        'confidence': rule['confidence'],
                        'lift': rule['lift'],
                        'support': rule['support'],
                        'antecedents': ', '.join(list(antecedents)),
                        'rule_type': f"{', '.join(list(antecedents))} → {item}"
                    })
        
        # Remove duplicates and sort by confidence
        seen = set()
        unique_recommendations = []
        for rec in recommendations:
            if rec['item'] not in seen:
                seen.add(rec['item'])
                unique_recommendations.append(rec)
        
        # Sort by confidence and return top N
        unique_recommendations.sort(key=lambda x: x['confidence'], reverse=True)
        
        print(f"✓ Found {len(unique_recommendations)} unique recommendations")
        return unique_recommendations[:max_recommendations]
    
    def get_rules(self):
        return self.rules
    
    def get_rule_statistics(self):
        """Get statistics about generated rules"""
        if self.rules is None or len(self.rules) == 0:
            return {}
        
        stats = {
            'total_rules': len(self.rules),
            'execution_time': self.execution_time,
            'max_confidence': self.rules['confidence'].max(),
            'min_confidence': self.rules['confidence'].min(),
            'avg_confidence': self.rules['confidence'].mean(),
            'max_lift': self.rules['lift'].max(),
            'min_lift': self.rules['lift'].min(),
            'avg_lift': self.rules['lift'].mean(),
        }
        
        # Rule size distribution (antecedents + consequents)
        rule_sizes = []
        for _, rule in self.rules.iterrows():
            size = len(rule['antecedents']) + len(rule['consequents'])
            rule_sizes.append(size)
        
        if rule_sizes:
            stats['avg_rule_size'] = np.mean(rule_sizes)
            stats['max_rule_size'] = max(rule_sizes)
            stats['min_rule_size'] = min(rule_sizes)
        
        return stats
    
    def get_top_rules(self, n=10):
        """Get top N association rules by confidence"""
        if self.rules is None:
            return []
        
        top_n = self.rules.head(n)
        return [
            {
                'antecedents': list(rule['antecedents']),
                'consequents': list(rule['consequents']),
                'confidence': rule['confidence'],
                'lift': rule['lift'],
                'support': rule['support']
            }
            for _, rule in top_n.iterrows()
        ]