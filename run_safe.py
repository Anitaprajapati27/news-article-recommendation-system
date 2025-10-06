from src.data_loader import DataLoader
from src.fim_algorithms import FIMAlgorithms
from src.association_rules import AssociationRules
import pandas as pd

def run_memory_safe_demo():
    """Run a memory-safe demonstration"""
    print("Running Memory-Safe FIM Demo")
    print("=" * 50)
    
    # Initialize components
    data_loader = DataLoader()
    fim_processor = FIMAlgorithms()
    rule_generator = AssociationRules()
    
    # Load data with small size
    print("1. Loading data...")
    data_loader.load_behaviors_data(max_transactions=5000)  # Small dataset
    
    # Get transactions
    transactions = data_loader.get_transactions()
    print(f"✓ Loaded {len(transactions)} transactions")
    
    # Set up FIM processor
    print("2. Setting up FIM processor...")
    fim_processor.set_transactions(transactions)
    
    # Mine with safe parameters
    print("3. Mining frequent itemsets...")
    try:
        itemsets, time_taken = fim_processor.mine_frequent_itemsets(
            algorithm='fpgrowth',  # Most memory efficient
            min_support=0.3,       # High support to reduce itemsets
            max_len=2              # Only pairs
        )
        print(f"✓ Mining successful! Found {len(itemsets)} itemsets in {time_taken:.2f}s")
        
        # Generate rules
        print("4. Generating association rules...")
        rule_generator.set_frequent_itemsets(itemsets)
        rules = rule_generator.generate_rules(
            min_confidence=0.6,
            min_lift=1.0
        )
        
        if rules is not None:
            print(f"✓ Generated {len(rules)} association rules")
            
            # Test recommendations
            print("5. Testing recommendations...")
            recommendations = rule_generator.get_recommendations(['N001'], max_recommendations=3)
            print(f"✓ Found {len(recommendations)} recommendations")
            
            for i, rec in enumerate(recommendations, 1):
                print(f"   {i}. {rec['item']} (conf: {rec['confidence']:.3f})")
        
    except Exception as e:
        print(f"❌ Error: {e}")
        print("Trying with even more conservative parameters...")
        
        # Try with ultra-conservative parameters
        try:
            itemsets, time_taken = fim_processor.mine_frequent_itemsets(
                algorithm='fpgrowth',
                min_support=0.5,  # Very high support
                max_len=2
            )
            print(f"✓ Success with conservative parameters! Found {len(itemsets)} itemsets")
        except Exception as e2:
            print(f"❌ Still failing: {e2}")
            print("Using sample data only...")

if __name__ == "__main__":
    run_memory_safe_demo()