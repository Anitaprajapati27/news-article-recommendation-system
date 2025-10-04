import tkinter as tk
from tkinter import ttk, messagebox, scrolledtext
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import seaborn as sns
import pandas as pd
from data_processor import DataProcessor
from algorithm import FrequentItemsetMiner
import networkx as nx
from collections import Counter
import numpy as np

class NewsRecommendationGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("Advanced News Recommendation System")
        self.root.geometry("1400x900")
        
        # Initialize components
        self.data_processor = DataProcessor()
        self.miner = FrequentItemsetMiner()
        
        # Initialize attributes to avoid AttributeError
        self.transactions = []
        self.keywords_text = None
        self.search_results_text = None
        self.rec_text = None
        self.stats_text = None
        self.trans_text = None
        self.articles_text = None
        self.itemsets_text = None
        self.rules_text = None
        self.mining_stats_text = None
        
        # Setup GUI first
        self.setup_gui()
        
        # Then load data
        self.load_data()
    
    def load_data(self):
        """Load the MIND dataset"""
        try:
            self.root.config(cursor="watch")
            
            loading_window = tk.Toplevel(self.root)
            loading_window.title("Loading Dataset")
            loading_window.geometry("500x250")
            loading_window.transient(self.root)
            loading_window.grab_set()
            
            status_label = ttk.Label(loading_window, 
                                    text="Loading MIND dataset with advanced features...\n\n"
                                         "This may take a moment as we:\n"
                                         "• Load articles and user behaviors\n"
                                         "• Extract keywords from content\n"
                                         "• Prepare data for analysis",
                                    justify='center')
            status_label.pack(pady=20)
            
            progress = ttk.Progressbar(loading_window, mode='indeterminate')
            progress.pack(pady=10)
            progress.start()
            
            loading_window.update()
            
            # Load dataset
            success = self.data_processor.load_mind_dataset(sample_size=0.3)
            
            if success:
                self.transactions = self.data_processor.get_transactions()
                if self.transactions:
                    # Try mlxtend first, fall back to manual if too large
                    use_mlxtend = len(self.transactions) <= 10000
                    self.miner.set_transactions(self.transactions, use_mlxtend=use_mlxtend)
                    
                    stats = self.data_processor.get_dataset_stats()
                    status_label.config(
                        text=f"✓ Dataset loaded successfully!\n\n"
                             f"• Articles: {stats.get('total_articles', 0)}\n"
                             f"• Transactions: {stats.get('transactions', 0)}\n"
                             f"• Categories: {stats.get('categories', 0)}\n"
                             f"• Keywords extracted: {stats.get('articles_with_keywords', 0)}"
                    )
                    
                loading_window.update()
                loading_window.after(2000, loading_window.destroy)
            
            self.root.config(cursor="")
            
            # Update displays after data is loaded
            self.update_data_displays()
            
        except Exception as e:
            self.root.config(cursor="")
            messagebox.showerror("Error", f"Failed to load data: {str(e)}")
    
    def setup_gui(self):
        """Setup the main GUI layout"""
        # Create notebook for tabs
        notebook = ttk.Notebook(self.root)
        notebook.pack(fill='both', expand=True, padx=10, pady=10)
        
        # Create tabs
        self.setup_data_tab(notebook)
        self.setup_mining_tab(notebook)
        self.setup_results_tab(notebook)
        self.setup_recommendation_tab(notebook)
        self.setup_keyword_tab(notebook)
        self.setup_visualization_tab(notebook)
    
    def setup_data_tab(self, notebook):
        """Setup data overview tab"""
        data_frame = ttk.Frame(notebook)
        notebook.add(data_frame, text="📊 Data Overview")
        
        # Dataset statistics
        stats_frame = ttk.LabelFrame(data_frame, text="Dataset Statistics", padding=10)
        stats_frame.pack(fill='x', padx=10, pady=5)
        
        self.stats_text = scrolledtext.ScrolledText(stats_frame, height=8, width=100)
        self.stats_text.pack(fill='x', pady=5)
        
        # Sample data
        sample_frame = ttk.LabelFrame(data_frame, text="Sample Data", padding=10)
        sample_frame.pack(fill='both', expand=True, padx=10, pady=5)
        
        # Create notebook for sample data
        sample_notebook = ttk.Notebook(sample_frame)
        sample_notebook.pack(fill='both', expand=True)
        
        # Sample transactions
        trans_frame = ttk.Frame(sample_notebook)
        sample_notebook.add(trans_frame, text="Sample Transactions")
        
        self.trans_text = scrolledtext.ScrolledText(trans_frame, height=12, width=100)
        self.trans_text.pack(fill='both', expand=True)
        
        # Sample articles
        articles_frame = ttk.Frame(sample_notebook)
        sample_notebook.add(articles_frame, text="Sample Articles")
        
        self.articles_text = scrolledtext.ScrolledText(articles_frame, height=12, width=100)
        self.articles_text.pack(fill='both', expand=True)
    
    def setup_mining_tab(self, notebook):
        """Setup mining configuration tab"""
        mining_frame = ttk.Frame(notebook)
        notebook.add(mining_frame, text="⚒️ Mining Configuration")
        
        algo_frame = ttk.LabelFrame(mining_frame, text="Algorithm Settings", padding=10)
        algo_frame.pack(fill='x', padx=10, pady=5)
        
        # Algorithm selection
        ttk.Label(algo_frame, text="Algorithm:").grid(row=0, column=0, sticky='w', padx=5, pady=5)
        self.algorithm_var = tk.StringVar(value="fpgrowth")
        algo_combo = ttk.Combobox(algo_frame, textvariable=self.algorithm_var, 
                                 values=["apriori", "fpgrowth"], state="readonly")
        algo_combo.grid(row=0, column=1, sticky='w', padx=5, pady=5)
        
        # Implementation selection
        ttk.Label(algo_frame, text="Implementation:").grid(row=0, column=2, sticky='w', padx=5, pady=5)
        self.impl_var = tk.StringVar(value="auto")
        impl_combo = ttk.Combobox(algo_frame, textvariable=self.impl_var, 
                                 values=["auto", "mlxtend", "manual"], state="readonly")
        impl_combo.grid(row=0, column=3, sticky='w', padx=5, pady=5)
        
        # Support threshold
        ttk.Label(algo_frame, text="Minimum Support:").grid(row=1, column=0, sticky='w', padx=5, pady=5)
        self.support_var = tk.DoubleVar(value=0.1)
        support_scale = ttk.Scale(algo_frame, from_=0.01, to=0.3, variable=self.support_var, 
                                 orient='horizontal')
        support_scale.grid(row=1, column=1, columnspan=3, sticky='ew', padx=5, pady=5)
        self.support_label = ttk.Label(algo_frame, text="0.10")
        self.support_label.grid(row=1, column=4, padx=5, pady=5)
        
        # Max itemset length
        ttk.Label(algo_frame, text="Max Itemset Length:").grid(row=2, column=0, sticky='w', padx=5, pady=5)
        self.max_len_var = tk.IntVar(value=3)
        max_len_combo = ttk.Combobox(algo_frame, textvariable=self.max_len_var, 
                                    values=[2, 3, 4], state="readonly")
        max_len_combo.grid(row=2, column=1, sticky='w', padx=5, pady=5)
        
        # Confidence threshold
        ttk.Label(algo_frame, text="Minimum Confidence:").grid(row=3, column=0, sticky='w', padx=5, pady=5)
        self.confidence_var = tk.DoubleVar(value=0.7)
        confidence_scale = ttk.Scale(algo_frame, from_=0.1, to=1.0, variable=self.confidence_var, 
                                    orient='horizontal')
        confidence_scale.grid(row=3, column=1, columnspan=3, sticky='ew', padx=5, pady=5)
        self.confidence_label = ttk.Label(algo_frame, text="0.70")
        self.confidence_label.grid(row=3, column=4, padx=5, pady=5)
        
        # Lift threshold
        ttk.Label(algo_frame, text="Minimum Lift:").grid(row=4, column=0, sticky='w', padx=5, pady=5)
        self.lift_var = tk.DoubleVar(value=1.2)
        lift_scale = ttk.Scale(algo_frame, from_=0.5, to=5.0, variable=self.lift_var, 
                              orient='horizontal')
        lift_scale.grid(row=4, column=1, columnspan=3, sticky='ew', padx=5, pady=5)
        self.lift_label = ttk.Label(algo_frame, text="1.20")
        self.lift_label.grid(row=4, column=4, padx=5, pady=5)
        
        # Bind scale updates
        support_scale.configure(command=self.update_support_label)
        confidence_scale.configure(command=self.update_confidence_label)
        lift_scale.configure(command=self.update_lift_label)
        
        # Run buttons
        button_frame = ttk.Frame(algo_frame)
        button_frame.grid(row=5, column=0, columnspan=5, pady=10)
        
        ttk.Button(button_frame, text="Mine Frequent Itemsets", 
                  command=self.run_mining).pack(side='left', padx=5)
        ttk.Button(button_frame, text="Generate Association Rules", 
                  command=self.generate_rules).pack(side='left', padx=5)
        
        # Info text
        info_text = "💡 Tips:\n• Use FP-Growth for better performance\n• Start with support ≥ 0.1\n• Use 'auto' implementation for best results"
        info_label = ttk.Label(algo_frame, text=info_text, foreground="blue", font=("Arial", 9))
        info_label.grid(row=6, column=0, columnspan=5, pady=10, sticky='w')
    
    def setup_results_tab(self, notebook):
        """Setup results display tab"""
        results_frame = ttk.Frame(notebook)
        notebook.add(results_frame, text="📈 Results")
        
        # Create notebook for different result views
        results_notebook = ttk.Notebook(results_frame)
        results_notebook.pack(fill='both', expand=True, padx=10, pady=10)
        
        # Frequent itemsets tab
        itemsets_frame = ttk.Frame(results_notebook)
        results_notebook.add(itemsets_frame, text="Frequent Itemsets")
        
        self.itemsets_text = scrolledtext.ScrolledText(itemsets_frame, height=15, width=100)
        self.itemsets_text.pack(fill='both', expand=True, padx=5, pady=5)
        
        # Association rules tab
        rules_frame = ttk.Frame(results_notebook)
        results_notebook.add(rules_frame, text="Association Rules")
        
        self.rules_text = scrolledtext.ScrolledText(rules_frame, height=15, width=100)
        self.rules_text.pack(fill='both', expand=True, padx=5, pady=5)
        
        # Statistics tab
        stats_frame = ttk.Frame(results_notebook)
        results_notebook.add(stats_frame, text="Statistics")
        
        self.mining_stats_text = scrolledtext.ScrolledText(stats_frame, height=15, width=100)
        self.mining_stats_text.pack(fill='both', expand=True, padx=5, pady=5)
    
    def setup_recommendation_tab(self, notebook):
        """Setup recommendation tab"""
        rec_frame = ttk.Frame(notebook)
        notebook.add(rec_frame, text="🎯 Recommendations")
        
        # Input frame
        input_frame = ttk.LabelFrame(rec_frame, text="Input Articles", padding=10)
        input_frame.pack(fill='x', padx=10, pady=5)
        
        ttk.Label(input_frame, text="Enter article IDs (comma-separated):").pack(anchor='w')
        self.article_input = ttk.Entry(input_frame, width=80)
        self.article_input.pack(fill='x', pady=5)
        self.article_input.insert(0, "N1,N2")
        
        # Recommendation options
        options_frame = ttk.Frame(input_frame)
        options_frame.pack(fill='x', pady=5)
        
        ttk.Label(options_frame, text="Max recommendations:").pack(side='left', padx=5)
        self.max_rec_var = tk.IntVar(value=5)
        max_rec_spin = ttk.Spinbox(options_frame, from_=1, to=20, textvariable=self.max_rec_var, width=5)
        max_rec_spin.pack(side='left', padx=5)
        
        ttk.Button(input_frame, text="Get Recommendations", 
                  command=self.get_recommendations).pack(pady=5)
        
        # Recommendations display
        rec_display_frame = ttk.LabelFrame(rec_frame, text="Recommended Articles", padding=10)
        rec_display_frame.pack(fill='both', expand=True, padx=10, pady=5)
        
        self.rec_text = scrolledtext.ScrolledText(rec_display_frame, height=15, width=100)
        self.rec_text.pack(fill='both', expand=True)
    
    def setup_keyword_tab(self, notebook):
        """Setup keyword analysis tab"""
        keyword_frame = ttk.Frame(notebook)
        notebook.add(keyword_frame, text="🔤 Keyword Analysis")
        
        # Popular keywords
        popular_frame = ttk.LabelFrame(keyword_frame, text="Popular Keywords", padding=10)
        popular_frame.pack(fill='x', padx=10, pady=5)
        
        self.keywords_text = scrolledtext.ScrolledText(popular_frame, height=8, width=100)
        self.keywords_text.pack(fill='x', pady=5)
        
        # Keyword search
        search_frame = ttk.LabelFrame(keyword_frame, text="Keyword Search", padding=10)
        search_frame.pack(fill='x', padx=10, pady=5)
        
        ttk.Label(search_frame, text="Search keyword:").pack(side='left', padx=5)
        self.keyword_search_var = tk.StringVar()
        keyword_entry = ttk.Entry(search_frame, textvariable=self.keyword_search_var, width=30)
        keyword_entry.pack(side='left', padx=5)
        
        ttk.Button(search_frame, text="Search Articles", 
                  command=self.search_keyword).pack(side='left', padx=5)
        
        # Search results
        self.search_results_text = scrolledtext.ScrolledText(keyword_frame, height=10, width=100)
        self.search_results_text.pack(fill='both', expand=True, padx=10, pady=5)
    
    def setup_visualization_tab(self, notebook):
        """Setup visualization tab"""
        viz_frame = ttk.Frame(notebook)
        notebook.add(viz_frame, text="📊 Visualizations")
        
        # Visualization controls
        controls_frame = ttk.LabelFrame(viz_frame, text="Visualization Controls", padding=10)
        controls_frame.pack(fill='x', padx=10, pady=5)
        
        ttk.Label(controls_frame, text="Select Visualization:").pack(side='left', padx=5)
        self.viz_var = tk.StringVar(value="category_distribution")
        viz_combo = ttk.Combobox(controls_frame, textvariable=self.viz_var, 
                                values=["category_distribution", "support_distribution", 
                                       "confidence_distribution", "association_network"],
                                state="readonly")
        viz_combo.pack(side='left', padx=5)
        
        ttk.Button(controls_frame, text="Generate Visualization", 
                  command=self.generate_visualization).pack(side='left', padx=10)
        
        # Visualization canvas
        self.viz_frame = ttk.Frame(viz_frame)
        self.viz_frame.pack(fill='both', expand=True, padx=10, pady=5)
    
    def update_support_label(self, value):
        self.support_label.config(text=f"{float(value):.2f}")
    
    def update_confidence_label(self, value):
        self.confidence_label.config(text=f"{float(value):.2f}")
    
    def update_lift_label(self, value):
        self.lift_label.config(text=f"{float(value):.2f}")
    
    def update_data_displays(self):
        """Update all data displays"""
        self.update_data_overview()
        if hasattr(self, 'keywords_text') and self.keywords_text:
            self.update_keyword_display()
    
    def update_data_overview(self):
        """Update data overview displays"""
        # Update statistics
        stats = self.data_processor.get_dataset_stats()
        stats_text = "DATASET STATISTICS:\n" + "="*50 + "\n\n"
        
        stats_text += f"📊 Articles: {stats.get('total_articles', 0)}\n"
        stats_text += f"📈 Categories: {stats.get('categories', 0)}\n"
        stats_text += f"👥 User Behaviors: {stats.get('sampled_behaviors', 0)}\n"
        stats_text += f"🔄 Transactions: {stats.get('transactions', 0)}\n"
        stats_text += f"🏷️ Unique Items: {stats.get('unique_items', 0)}\n"
        stats_text += f"📏 Avg Transaction Length: {stats.get('avg_transaction_length', 0)}\n"
        stats_text += f"🔤 Articles with Keywords: {stats.get('articles_with_keywords', 0)}\n\n"
        
        if 'category_distribution' in stats:
            stats_text += "TOP CATEGORIES:\n"
            for category, count in list(stats['category_distribution'].items())[:5]:
                stats_text += f"  {category}: {count} articles\n"
        
        if hasattr(self, 'stats_text') and self.stats_text:
            self.stats_text.delete('1.0', tk.END)
            self.stats_text.insert('1.0', stats_text)
            self.stats_text.config(state='disabled')
        
        # Update sample transactions
        if hasattr(self, 'trans_text') and self.trans_text and hasattr(self, 'transactions'):
            trans_text = "SAMPLE USER TRANSACTIONS (Reading Histories):\n" + "="*60 + "\n\n"
            for i, transaction in enumerate(self.transactions[:10]):
                trans_text += f"User {i+1}: {', '.join(transaction[:8])}"
                if len(transaction) > 8:
                    trans_text += f" ... (+{len(transaction)-8} more)"
                trans_text += "\n"
            
            self.trans_text.delete('1.0', tk.END)
            self.trans_text.insert('1.0', trans_text)
            self.trans_text.config(state='disabled')
        
        # Update sample articles
        if hasattr(self, 'articles_text') and self.articles_text:
            sample_articles = self.data_processor.get_sample_articles(8)
            if sample_articles is not None:
                articles_text = "SAMPLE NEWS ARTICLES:\n" + "="*50 + "\n\n"
                for _, article in sample_articles.iterrows():
                    articles_text += f"📰 {article['article_id']}\n"
                    articles_text += f"   Category: {article['category']}\n"
                    articles_text += f"   Title: {article['title'][:80]}...\n\n"
                
                self.articles_text.delete('1.0', tk.END)
                self.articles_text.insert('1.0', articles_text)
                self.articles_text.config(state='disabled')
    
    def update_keyword_display(self):
        """Update keyword analysis display"""
        if not hasattr(self, 'keywords_text') or not self.keywords_text:
            return
            
        popular_keywords = self.data_processor.get_popular_keywords(25)
        
        keywords_text = "MOST POPULAR KEYWORDS ACROSS ARTICLES:\n" + "="*60 + "\n\n"
        
        for i, (keyword, count) in enumerate(popular_keywords, 1):
            keywords_text += f"{i:2d}. {keyword:15s} ({count} occurrences)\n"
        
        self.keywords_text.delete('1.0', tk.END)
        self.keywords_text.insert('1.0', keywords_text)
        self.keywords_text.config(state='disabled')
    
    def run_mining(self):
        """Run frequent itemset mining"""
        try:
            algorithm = self.algorithm_var.get()
            min_support = self.support_var.get()
            max_len = self.max_len_var.get()
            implementation = self.impl_var.get()
            
            use_mlxtend = implementation == "mlxtend" or (implementation == "auto" and len(self.transactions) <= 10000)
            
            self.root.config(cursor="watch")
            self.root.update()
            
            frequent_itemsets, exec_time = self.miner.mine_frequent_itemsets(
                algorithm=algorithm,
                min_support=min_support,
                max_len=max_len,
                use_mlxtend=use_mlxtend
            )
            
            # Display results
            self.display_frequent_itemsets(frequent_itemsets, exec_time)
            
            self.root.config(cursor="")
            
        except Exception as e:
            self.root.config(cursor="")
            messagebox.showerror("Error", f"Mining failed: {str(e)}")
    
    def generate_rules(self):
        """Generate association rules"""
        try:
            min_confidence = self.confidence_var.get()
            min_lift = self.lift_var.get()
            implementation = self.impl_var.get()
            
            use_mlxtend = implementation == "mlxtend" or (implementation == "auto" and len(self.transactions) <= 10000)
            
            self.root.config(cursor="watch")
            self.root.update()
            
            rules = self.miner.generate_association_rules(
                min_confidence=min_confidence,
                min_lift=min_lift,
                use_mlxtend=use_mlxtend
            )
            
            # Display rules
            self.display_association_rules(rules)
            
            # Update statistics
            self.display_mining_statistics()
            
            self.root.config(cursor="")
            
        except Exception as e:
            self.root.config(cursor="")
            messagebox.showerror("Error", f"Rule generation failed: {str(e)}")
    
    def display_frequent_itemsets(self, itemsets, exec_time):
        """Display frequent itemsets"""
        if not hasattr(self, 'itemsets_text') or not self.itemsets_text:
            return
            
        text = f"FREQUENT ITEMSETS (Mined in {exec_time:.2f}s)\n"
        text += "="*70 + "\n\n"
        
        if len(itemsets) == 0:
            text += "No frequent itemsets found with current parameters.\n"
            text += "Try decreasing the minimum support value."
        else:
            text += f"Found {len(itemsets)} frequent itemsets\n\n"
            
            # Show itemset size distribution
            itemsets['size'] = itemsets['itemsets'].apply(len)
            size_counts = itemsets['size'].value_counts().sort_index()
            text += "Itemset Size Distribution:\n"
            for size, count in size_counts.items():
                text += f"  Size {size}: {count} itemsets\n"
            text += "\n"
            
            # Show top itemsets
            text += "TOP FREQUENT ITEMSETS:\n" + "-"*50 + "\n"
            for i, (_, row) in enumerate(itemsets.head(20).iterrows()):
                items = ', '.join(list(row['itemsets']))
                text += f"{i+1:2d}. {{{items}}} | Support: {row['support']:.3f}\n"
        
        self.itemsets_text.delete('1.0', tk.END)
        self.itemsets_text.insert('1.0', text)
        self.itemsets_text.config(state='disabled')
    
    def display_association_rules(self, rules):
        """Display association rules"""
        if not hasattr(self, 'rules_text') or not self.rules_text:
            return
            
        text = "ASSOCIATION RULES\n"
        text += "="*70 + "\n\n"
        
        if rules is None or len(rules) == 0:
            text += "No association rules found with current parameters.\n"
            text += "Try decreasing the minimum confidence value or mining more itemsets."
        else:
            text += f"Found {len(rules)} association rules\n\n"
            
            # Show rule statistics
            if 'confidence' in rules.columns:
                text += f"Confidence range: {rules['confidence'].min():.3f} - {rules['confidence'].max():.3f}\n"
            if 'lift' in rules.columns:
                text += f"Lift range: {rules['lift'].min():.3f} - {rules['lift'].max():.3f}\n"
            text += "\n"
            
            # Show top rules
            text += "TOP ASSOCIATION RULES:\n" + "-"*60 + "\n"
            for i, (_, rule) in enumerate(rules.head(15).iterrows()):
                antecedents = ', '.join(list(rule['antecedents']))
                consequents = ', '.join(list(rule['consequents']))
                text += f"{i+1:2d}. {antecedents} → {consequents}\n"
                text += f"     Confidence: {rule['confidence']:.3f} | "
                text += f"Lift: {rule['lift']:.3f} | "
                text += f"Support: {rule['support']:.3f}\n\n"
        
        self.rules_text.delete('1.0', tk.END)
        self.rules_text.insert('1.0', text)
        self.rules_text.config(state='disabled')
    
    def display_mining_statistics(self):
        """Display mining statistics"""
        if not hasattr(self, 'mining_stats_text') or not self.mining_stats_text:
            return
            
        text = "MINING STATISTICS\n"
        text += "="*70 + "\n\n"
        
        # Itemset statistics
        itemset_stats = self.miner.get_itemset_statistics()
        if itemset_stats:
            text += "FREQUENT ITEMSET STATISTICS:\n"
            text += f"Total itemsets: {itemset_stats['total_itemsets']}\n"
            text += f"Support range: {itemset_stats['min_support']:.3f} - {itemset_stats['max_support']:.3f}\n"
            text += f"Average support: {itemset_stats['avg_support']:.3f}\n\n"
            
            if 'itemset_sizes' in itemset_stats:
                text += "ITEMSET SIZE DISTRIBUTION:\n"
                for size, count in itemset_stats['itemset_sizes'].items():
                    text += f"  Size {size}: {count} itemsets\n"
                text += "\n"
        
        # Rule statistics
        if self.miner.association_rules is not None and len(self.miner.association_rules) > 0:
            rules = self.miner.association_rules
            text += "ASSOCIATION RULE STATISTICS:\n"
            text += f"Total rules: {len(rules)}\n"
            if 'confidence' in rules.columns:
                text += f"Confidence range: {rules['confidence'].min():.3f} - {rules['confidence'].max():.3f}\n"
            if 'lift' in rules.columns:
                text += f"Lift range: {rules['lift'].min():.3f} - {rules['lift'].max():.3f}\n"
            if 'support' in rules.columns:
                text += f"Support range: {rules['support'].min():.3f} - {rules['support'].max():.3f}\n"
        
        self.mining_stats_text.delete('1.0', tk.END)
        self.mining_stats_text.insert('1.0', text)
        self.mining_stats_text.config(state='disabled')

    def get_recommendations(self):
        """Get recommendations based on input articles"""
        try:
            input_text = self.article_input.get().strip()
            if not input_text:
                messagebox.showwarning("Warning", "Please enter article IDs")
                return
            
            input_items = [item.strip() for item in input_text.split(',')]
            max_recommendations = self.max_rec_var.get()
            
            # Validate input articles exist
            valid_articles = []
            invalid_articles = []
            
            for article_id in input_items:
                article_info = self.data_processor.get_article_info([article_id])
                if article_info is not None and len(article_info) > 0:
                    valid_articles.append(article_id)
                else:
                    invalid_articles.append(article_id)
            
            if not valid_articles:
                messagebox.showwarning("Warning", "No valid article IDs found")
                return
            
            if invalid_articles:
                messagebox.showwarning("Warning", 
                    f"Invalid article IDs: {', '.join(invalid_articles)}\n"
                    f"Using valid articles: {', '.join(valid_articles)}")
            
            recommendations = self.miner.get_recommendations(valid_articles, max_recommendations)
            
            # Display recommendations
            self.display_recommendations(valid_articles, recommendations)
            
        except Exception as e:
            messagebox.showerror("Error", f"Recommendation failed: {str(e)}")

    def display_recommendations(self, input_articles, recommendations):
        """Display recommendations with article details"""
        if not hasattr(self, 'rec_text') or not self.rec_text:
            return
            
        text = f"RECOMMENDATIONS BASED ON: {', '.join(input_articles)}\n"
        text += "="*80 + "\n\n"
        
        # Show input articles info
        text += "INPUT ARTICLES:\n"
        input_info = self.data_processor.get_article_info(input_articles)
        if input_info is not None:
            for _, article in input_info.iterrows():
                keywords = self.data_processor.get_article_keywords(article['article_id'])
                text += f"📰 {article['article_id']} - {article['category']}\n"
                text += f"   Title: {article['title']}\n"
                if keywords:
                    text += f"   Keywords: {', '.join(keywords[:5])}\n"
                text += "\n"
        
        text += "RECOMMENDED ARTICLES:\n" + "-"*50 + "\n\n"
        
        if not recommendations:
            text += "No recommendations found.\n"
            text += "Try:\n• Using different input articles\n• Adjusting mining parameters\n• Generating more association rules"
        else:
            for i, rec in enumerate(recommendations, 1):
                article_info = self.data_processor.get_article_info([rec['item']])
                keywords = self.data_processor.get_article_keywords(rec['item'])
                
                text += f"{i}. 🎯 {rec['item']}\n"
                
                if article_info is not None and len(article_info) > 0:
                    article = article_info.iloc[0]
                    text += f"   Category: {article['category']}\n"
                    text += f"   Title: {article['title']}\n"
                
                text += f"   Confidence: {rec['confidence']:.3f}\n"
                text += f"   Lift: {rec['lift']:.3f}\n"
                text += f"   Support: {rec['support']:.3f}\n"
                
                if keywords:
                    text += f"   Keywords: {', '.join(keywords[:5])}\n"
                
                text += "\n"
        
        self.rec_text.delete('1.0', tk.END)
        self.rec_text.insert('1.0', text)
        self.rec_text.config(state='disabled')

    def search_keyword(self):
        """Search articles by keyword"""
        if not hasattr(self, 'search_results_text') or not self.search_results_text:
            return
            
        keyword = self.keyword_search_var.get().strip().lower()
        if not keyword:
            messagebox.showwarning("Warning", "Please enter a keyword to search")
            return
        
        matching_articles = self.data_processor.get_articles_by_keyword(keyword)
        
        text = f"ARTICLES CONTAINING KEYWORD: '{keyword}'\n"
        text += "="*70 + "\n\n"
        
        if not matching_articles:
            text += f"No articles found containing the keyword '{keyword}'\n"
            text += "Try a different keyword or check the popular keywords list."
        else:
            text += f"Found {len(matching_articles)} articles\n\n"
            
            for i, article in enumerate(matching_articles[:15], 1):
                text += f"{i}. {article['article_id']} - {article['category']}\n"
                text += f"   Title: {article['title']}\n"
                text += f"   Keywords: {', '.join(article['keywords'][:8])}\n\n"
            
            if len(matching_articles) > 15:
                text += f"... and {len(matching_articles) - 15} more articles\n"
        
        self.search_results_text.delete('1.0', tk.END)
        self.search_results_text.insert('1.0', text)
        self.search_results_text.config(state='disabled')

    def generate_visualization(self):
        """Generate selected visualization"""
        try:
            viz_type = self.viz_var.get()
            
            # Clear previous visualization
            for widget in self.viz_frame.winfo_children():
                widget.destroy()
            
            # Create figure
            fig, ax = plt.subplots(figsize=(10, 6))
            
            if viz_type == "category_distribution":
                self._plot_category_distribution(ax)
            elif viz_type == "support_distribution" and self.miner.frequent_itemsets is not None:
                self._plot_support_distribution(ax)
            elif viz_type == "confidence_distribution" and self.miner.association_rules is not None:
                self._plot_confidence_distribution(ax)
            elif viz_type == "association_network" and self.miner.association_rules is not None:
                self._plot_association_network(ax)
            else:
                ax.text(0.5, 0.5, 'No data available for visualization\nRun mining first', 
                    ha='center', va='center', transform=ax.transAxes, fontsize=12)
                ax.set_title('No Data Available')
            
            plt.tight_layout()
            
            # Embed in tkinter
            canvas = FigureCanvasTkAgg(fig, self.viz_frame)
            canvas.draw()
            canvas.get_tk_widget().pack(fill='both', expand=True)
            
            # Add toolbar
            toolbar = ttk.Frame(self.viz_frame)
            toolbar.pack(fill='x')
            ttk.Button(toolbar, text="Save Figure", 
                    command=lambda: self.save_figure(fig)).pack(side='right', padx=5, pady=2)
            
        except Exception as e:
            messagebox.showerror("Error", f"Visualization failed: {str(e)}")

    def _plot_category_distribution(self, ax):
        """Plot category distribution"""
        stats = self.data_processor.get_dataset_stats()
        if 'category_distribution' in stats:
            categories = list(stats['category_distribution'].keys())[:10]
            counts = list(stats['category_distribution'].values())[:10]
            
            bars = ax.bar(categories, counts, color='skyblue', edgecolor='navy')
            ax.set_title('Top News Categories Distribution', fontsize=14, fontweight='bold')
            ax.set_xlabel('Categories')
            ax.set_ylabel('Number of Articles')
            ax.tick_params(axis='x', rotation=45)
            
            # Add value labels on bars
            for bar in bars:
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height,
                    f'{int(height)}', ha='center', va='bottom')
        else:
            ax.text(0.5, 0.5, 'No category data available', 
                ha='center', va='center', transform=ax.transAxes)

    def _plot_support_distribution(self, ax):
        """Plot support distribution of frequent itemsets"""
        itemsets = self.miner.frequent_itemsets
        supports = itemsets['support']
        
        ax.hist(supports, bins=20, alpha=0.7, color='lightgreen', edgecolor='green')
        ax.set_title('Distribution of Itemset Support Values', fontsize=14, fontweight='bold')
        ax.set_xlabel('Support')
        ax.set_ylabel('Frequency')
        ax.grid(True, alpha=0.3)
        
        # Add statistics
        mean_support = supports.mean()
        ax.axvline(mean_support, color='red', linestyle='--', label=f'Mean: {mean_support:.3f}')
        ax.legend()

    def _plot_confidence_distribution(self, ax):
        """Plot confidence distribution of association rules"""
        rules = self.miner.association_rules
        confidences = rules['confidence']
        
        ax.hist(confidences, bins=20, alpha=0.7, color='lightcoral', edgecolor='red')
        ax.set_title('Distribution of Rule Confidence Values', fontsize=14, fontweight='bold')
        ax.set_xlabel('Confidence')
        ax.set_ylabel('Frequency')
        ax.grid(True, alpha=0.3)
        
        # Add statistics
        mean_confidence = confidences.mean()
        ax.axvline(mean_confidence, color='blue', linestyle='--', label=f'Mean: {mean_confidence:.3f}')
        ax.legend()

    def _plot_association_network(self, ax):
        """Plot association rules as a network graph"""
        rules = self.miner.association_rules.head(20)  # Limit for clarity
        
        G = nx.DiGraph()
        
        # Add nodes and edges
        for _, rule in rules.iterrows():
            antecedents = list(rule['antecedents'])
            consequents = list(rule['consequents'])
            
            if antecedents and consequents:
                source = antecedents[0]
                target = consequents[0]
                confidence = rule['confidence']
                
                G.add_edge(source, target, weight=confidence)
        
        if len(G.edges()) == 0:
            ax.text(0.5, 0.5, 'No association rules to display\nTry generating more rules', 
                ha='center', va='center', transform=ax.transAxes)
            ax.set_title('Association Rules Network')
            return
        
        # Create layout
        pos = nx.spring_layout(G, k=1, iterations=50)
        
        # Draw network
        nodes = nx.draw_networkx_nodes(G, pos, node_color='lightblue', 
                                    node_size=500, alpha=0.7, ax=ax)
        edges = nx.draw_networkx_edges(G, pos, edge_color='gray', 
                                    width=2, alpha=0.6, ax=ax,
                                    connectionstyle="arc3,rad=0.1")
        labels = nx.draw_networkx_labels(G, pos, font_size=8, ax=ax)
        
        # Add edge labels (confidence)
        edge_labels = {(u, v): f'{d["weight"]:.2f}' for u, v, d in G.edges(data=True)}
        nx.draw_networkx_edge_labels(G, pos, edge_labels=edge_labels, 
                                font_size=6, ax=ax)
        
        ax.set_title('Association Rules Network\n(Edges show confidence)', 
                    fontsize=14, fontweight='bold')
        ax.axis('off')

    def save_figure(self, fig):
        """Save the current figure"""
        from tkinter import filedialog
        filename = filedialog.asksaveasfilename(
            defaultextension=".png",
            filetypes=[("PNG files", "*.png"), ("PDF files", "*.pdf"), ("All files", "*.*")]
        )
        if filename:
            fig.savefig(filename, dpi=300, bbox_inches='tight')
            messagebox.showinfo("Success", f"Figure saved as {filename}")