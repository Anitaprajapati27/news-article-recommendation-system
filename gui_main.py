import tkinter as tk
from tkinter import ttk, messagebox, scrolledtext
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import seaborn as sns
import pandas as pd
from data_loader import DataLoader
from fim_algorithms import FIMAlgorithms
from association_rules import AssociationRules

class FIMNewsRecommender:
    def __init__(self, root):
        self.root = root
        self.root.title("News Recommendation - Frequent Itemset Mining")
        self.root.geometry("1200x800")
        
        # Initialize components
        self.data_loader = DataLoader()
        self.fim_processor = FIMAlgorithms()
        self.rule_generator = AssociationRules()
        
        # Data state
        self.transactions_loaded = False
        self.itemsets_mined = False
        self.rules_generated = False
        
        # Setup GUI
        self.setup_gui()
        
        # Load data
        self.load_data()
    
    def load_data(self):
        """Load user behavior data"""
        try:
            self.root.config(cursor="watch")
            self.root.update()
            
            # Show loading dialog
            loading_window = tk.Toplevel(self.root)
            loading_window.title("Loading Data")
            loading_window.geometry("400x150")
            loading_window.transient(self.root)
            loading_window.grab_set()
            
            status_label = ttk.Label(loading_window, 
                                    text="Loading user behavior data...\nThis may take a moment.",
                                    justify='center')
            status_label.pack(pady=20)
            
            progress = ttk.Progressbar(loading_window, mode='indeterminate')
            progress.pack(pady=10)
            progress.start()
            
            loading_window.update()
            
            # Load data
            success = self.data_loader.load_behaviors_data()
            
            if success:
                self.transactions_loaded = True
                self.fim_processor.set_transactions(self.data_loader.get_transactions())
                
                stats = self.data_loader.get_transaction_stats()
                status_label.config(
                    text=f"✓ Data loaded successfully!\n\n"
                         f"• Transactions: {stats.get('total_transactions', 0)}\n"
                         f"• Unique Items: {stats.get('total_unique_items', 0)}\n"
                         f"• Avg Transaction Length: {stats.get('avg_transaction_length', 0):.1f}"
                )
                
                # Update data overview
                self.update_data_overview()
                
            loading_window.update()
            loading_window.after(2000, loading_window.destroy)
            
            self.root.config(cursor="")
            
        except Exception as e:
            self.root.config(cursor="")
            messagebox.showerror("Error", f"Failed to load data: {str(e)}")
    
    def setup_gui(self):
        """Setup the main GUI"""
        # Create notebook for tabs
        notebook = ttk.Notebook(self.root)
        notebook.pack(fill='both', expand=True, padx=10, pady=10)
        
        # Create tabs
        self.setup_data_tab(notebook)
        self.setup_mining_tab(notebook)
        self.setup_rules_tab(notebook)
        self.setup_recommendation_tab(notebook)
        self.setup_results_tab(notebook)
    
    def setup_data_tab(self, notebook):
        """Setup data overview tab"""
        data_frame = ttk.Frame(notebook)
        notebook.add(data_frame, text="📊 Data Overview")
        
        # Statistics frame
        stats_frame = ttk.LabelFrame(data_frame, text="Dataset Statistics", padding=10)
        stats_frame.pack(fill='x', padx=10, pady=5)
        
        self.stats_text = scrolledtext.ScrolledText(stats_frame, height=8, width=100)
        self.stats_text.pack(fill='x', pady=5)
        
        # Sample transactions frame
        sample_frame = ttk.LabelFrame(data_frame, text="Sample User Transactions", padding=10)
        sample_frame.pack(fill='both', expand=True, padx=10, pady=5)
        
        self.sample_text = scrolledtext.ScrolledText(sample_frame, height=15, width=100)
        self.sample_text.pack(fill='both', expand=True)
    
    def setup_mining_tab(self, notebook):
        """Setup mining configuration tab"""
        mining_frame = ttk.Frame(notebook)
        notebook.add(mining_frame, text="⚒️ FIM Mining")
        
        # Algorithm settings
        algo_frame = ttk.LabelFrame(mining_frame, text="FIM Algorithm Settings", padding=10)
        algo_frame.pack(fill='x', padx=10, pady=5)
        
        # Algorithm selection
        ttk.Label(algo_frame, text="Algorithm:").grid(row=0, column=0, sticky='w', padx=5, pady=5)
        self.algorithm_var = tk.StringVar(value="fpgrowth")
        algo_combo = ttk.Combobox(algo_frame, textvariable=self.algorithm_var, 
                                 values=["apriori", "fpgrowth"], state="readonly")
        algo_combo.grid(row=0, column=1, sticky='w', padx=5, pady=5)
        
        # Support threshold
        ttk.Label(algo_frame, text="Minimum Support:").grid(row=1, column=0, sticky='w', padx=5, pady=5)
        self.support_var = tk.DoubleVar(value=0.1)
        support_scale = ttk.Scale(algo_frame, from_=0.01, to=0.5, variable=self.support_var, 
                                 orient='horizontal')
        support_scale.grid(row=1, column=1, sticky='ew', padx=5, pady=5)
        self.support_label = ttk.Label(algo_frame, text="0.10")
        self.support_label.grid(row=1, column=2, padx=5, pady=5)
        
        # Max itemset length
        ttk.Label(algo_frame, text="Max Itemset Length:").grid(row=2, column=0, sticky='w', padx=5, pady=5)
        self.max_len_var = tk.IntVar(value=3)
        max_len_combo = ttk.Combobox(algo_frame, textvariable=self.max_len_var, 
                                    values=[2, 3, 4, 5], state="readonly")
        max_len_combo.grid(row=2, column=1, sticky='w', padx=5, pady=5)
        
        # Bind scale updates
        support_scale.configure(command=self.update_support_label)
        
        # Run mining button
        ttk.Button(algo_frame, text="Run Frequent Itemset Mining", 
                  command=self.run_mining).grid(row=3, column=0, columnspan=3, pady=10)
        
        # Mining results
        results_frame = ttk.LabelFrame(mining_frame, text="Mining Results", padding=10)
        results_frame.pack(fill='both', expand=True, padx=10, pady=5)
        
        self.mining_results_text = scrolledtext.ScrolledText(results_frame, height=15, width=100)
        self.mining_results_text.pack(fill='both', expand=True)
    
    def setup_rules_tab(self, notebook):
        """Setup association rules tab"""
        rules_frame = ttk.Frame(notebook)
        notebook.add(rules_frame, text="📈 Association Rules")
        
        # Rule generation settings
        rules_settings_frame = ttk.LabelFrame(rules_frame, text="Rule Generation Settings", padding=10)
        rules_settings_frame.pack(fill='x', padx=10, pady=5)
        
        # Confidence threshold
        ttk.Label(rules_settings_frame, text="Minimum Confidence:").grid(row=0, column=0, sticky='w', padx=5, pady=5)
        self.confidence_var = tk.DoubleVar(value=0.5)
        confidence_scale = ttk.Scale(rules_settings_frame, from_=0.1, to=1.0, variable=self.confidence_var, 
                                    orient='horizontal')
        confidence_scale.grid(row=0, column=1, sticky='ew', padx=5, pady=5)
        self.confidence_label = ttk.Label(rules_settings_frame, text="0.50")
        self.confidence_label.grid(row=0, column=2, padx=5, pady=5)
        
        # Lift threshold
        ttk.Label(rules_settings_frame, text="Minimum Lift:").grid(row=1, column=0, sticky='w', padx=5, pady=5)
        self.lift_var = tk.DoubleVar(value=1.0)
        lift_scale = ttk.Scale(rules_settings_frame, from_=0.5, to=5.0, variable=self.lift_var, 
                              orient='horizontal')
        lift_scale.grid(row=1, column=1, sticky='ew', padx=5, pady=5)
        self.lift_label = ttk.Label(rules_settings_frame, text="1.00")
        self.lift_label.grid(row=1, column=2, padx=5, pady=5)
        
        # Bind scale updates
        confidence_scale.configure(command=self.update_confidence_label)
        lift_scale.configure(command=self.update_lift_label)
        
        # Generate rules button
        ttk.Button(rules_settings_frame, text="Generate Association Rules", 
                  command=self.generate_rules).grid(row=2, column=0, columnspan=3, pady=10)
        
        # Rules results
        rules_results_frame = ttk.LabelFrame(rules_frame, text="Association Rules", padding=10)
        rules_results_frame.pack(fill='both', expand=True, padx=10, pady=5)
        
        self.rules_results_text = scrolledtext.ScrolledText(rules_results_frame, height=15, width=100)
        self.rules_results_text.pack(fill='both', expand=True)
    
    def setup_recommendation_tab(self, notebook):
        """Setup recommendation tab"""
        rec_frame = ttk.Frame(notebook)
        notebook.add(rec_frame, text="🎯 Recommendations")
        
        # Input frame
        input_frame = ttk.LabelFrame(rec_frame, text="Get Recommendations", padding=10)
        input_frame.pack(fill='x', padx=10, pady=5)
        
        ttk.Label(input_frame, text="Enter article IDs (comma-separated):").pack(anchor='w')
        self.article_input = ttk.Entry(input_frame, width=80)
        self.article_input.pack(fill='x', pady=5)
        self.article_input.insert(0, "N001,N005")
        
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
    
    def setup_results_tab(self, notebook):
        """Setup results and statistics tab"""
        results_frame = ttk.Frame(notebook)
        notebook.add(results_frame, text="📋 Results Summary")
        
        # Statistics display
        stats_frame = ttk.LabelFrame(results_frame, text="Mining & Rules Statistics", padding=10)
        stats_frame.pack(fill='both', expand=True, padx=10, pady=5)
        
        self.stats_summary_text = scrolledtext.ScrolledText(stats_frame, height=20, width=100)
        self.stats_summary_text.pack(fill='both', expand=True)
    
    def update_support_label(self, value):
        self.support_label.config(text=f"{float(value):.2f}")
    
    def update_confidence_label(self, value):
        self.confidence_label.config(text=f"{float(value):.2f}")
    
    def update_lift_label(self, value):
        self.lift_label.config(text=f"{float(value):.2f}")
    
    def update_data_overview(self):
        """Update data overview tab"""
        if not self.transactions_loaded:
            return
        
        stats = self.data_loader.get_transaction_stats()
        sample_transactions = self.data_loader.get_sample_transactions(10)
        
        # Update statistics
        stats_text = "DATASET STATISTICS\n" + "="*50 + "\n\n"
        stats_text += f"📊 Total Transactions: {stats.get('total_transactions', 0)}\n"
        stats_text += f"🏷️ Unique Items: {stats.get('total_unique_items', 0)}\n"
        stats_text += f"📏 Average Transaction Length: {stats.get('avg_transaction_length', 0):.2f}\n"
        stats_text += f"📈 Max Transaction Length: {stats.get('max_transaction_length', 0)}\n"
        stats_text += f"📉 Min Transaction Length: {stats.get('min_transaction_length', 0)}\n\n"
        
        if 'length_distribution' in stats:
            stats_text += "TRANSACTION LENGTH DISTRIBUTION:\n"
            for length, count in sorted(stats['length_distribution'].items()):
                stats_text += f"  Length {length}: {count} transactions\n"
        
        self.stats_text.delete('1.0', tk.END)
        self.stats_text.insert('1.0', stats_text)
        self.stats_text.config(state='disabled')
        
        # Update sample transactions
        sample_text = "SAMPLE USER TRANSACTIONS (Reading Histories)\n" + "="*60 + "\n\n"
        for i, transaction in enumerate(sample_transactions, 1):
            sample_text += f"User {i}: {', '.join(transaction)}\n"
        
        self.sample_text.delete('1.0', tk.END)
        self.sample_text.insert('1.0', sample_text)
        self.sample_text.config(state='disabled')
    
    def run_mining(self):
        """Run frequent itemset mining"""
        if not self.transactions_loaded:
            messagebox.showwarning("Warning", "Please load data first")
            return
        
        try:
            algorithm = self.algorithm_var.get()
            min_support = self.support_var.get()
            max_len = self.max_len_var.get()
            
            self.root.config(cursor="watch")
            self.root.update()
            
            # Run mining
            frequent_itemsets, exec_time = self.fim_processor.mine_frequent_itemsets(
                algorithm=algorithm,
                min_support=min_support,
                max_len=max_len
            )
            
            self.itemsets_mined = True
            self.rule_generator.set_frequent_itemsets(frequent_itemsets)
            
            # Display results
            self.display_mining_results(frequent_itemsets, exec_time)
            
            # Update statistics
            self.update_results_summary()
            
            self.root.config(cursor="")
            
        except Exception as e:
            self.root.config(cursor="")
            messagebox.showerror("Error", f"Mining failed: {str(e)}")
    
    def generate_rules(self):
        """Generate association rules"""
        if not self.itemsets_mined:
            messagebox.showwarning("Warning", "Please run frequent itemset mining first")
            return
        
        try:
            min_confidence = self.confidence_var.get()
            min_lift = self.lift_var.get()
            
            self.root.config(cursor="watch")
            self.root.update()
            
            # Generate rules
            rules = self.rule_generator.generate_rules(
                min_confidence=min_confidence,
                min_lift=min_lift
            )
            
            self.rules_generated = True
            
            # Display results
            self.display_rules_results(rules)
            
            # Update statistics
            self.update_results_summary()
            
            self.root.config(cursor="")
            
        except Exception as e:
            self.root.config(cursor="")
            messagebox.showerror("Error", f"Rule generation failed: {str(e)}")
    
    def get_recommendations(self):
        """Get recommendations based on input articles"""
        if not self.rules_generated:
            messagebox.showwarning("Warning", "Please generate association rules first")
            return
        
        try:
            input_text = self.article_input.get().strip()
            if not input_text:
                messagebox.showwarning("Warning", "Please enter article IDs")
                return
            
            input_items = [item.strip() for item in input_text.split(',')]
            max_recommendations = self.max_rec_var.get()
            
            recommendations = self.rule_generator.get_recommendations(input_items, max_recommendations)
            
            # Display recommendations
            self.display_recommendations(input_items, recommendations)
            
        except Exception as e:
            messagebox.showerror("Error", f"Recommendation failed: {str(e)}")
    
    def display_mining_results(self, itemsets, exec_time):
        """Display mining results"""
        text = f"FREQUENT ITEMSET MINING RESULTS\n"
        text += f"Algorithm: {self.fim_processor.algorithm_used} | "
        text += f"Time: {exec_time:.2f}s\n"
        text += "="*70 + "\n\n"
        
        if len(itemsets) == 0:
            text += "No frequent itemsets found with current parameters.\n"
            text += "Try decreasing the minimum support value."
        else:
            text += f"Found {len(itemsets)} frequent itemsets\n\n"
            
            # Show itemset statistics
            stats = self.fim_processor.get_itemset_statistics()
            if 'itemset_sizes' in stats:
                text += "ITEMSET SIZE DISTRIBUTION:\n"
                for size, count in stats['itemset_sizes'].items():
                    text += f"  Size {size}: {count} itemsets\n"
            text += "\n"
            
            # Show top itemsets
            text += "TOP FREQUENT ITEMSETS:\n" + "-"*50 + "\n"
            top_itemsets = self.fim_processor.get_top_itemsets(15)
            for i, itemset_info in enumerate(top_itemsets, 1):
                items = ', '.join(itemset_info['itemset'])
                text += f"{i:2d}. {{{items}}} | Support: {itemset_info['support']:.3f}\n"
        
        self.mining_results_text.delete('1.0', tk.END)
        self.mining_results_text.insert('1.0', text)
        self.mining_results_text.config(state='disabled')
    
    def display_rules_results(self, rules):
        """Display association rules results"""
        text = "ASSOCIATION RULES RESULTS\n"
        text += "="*70 + "\n\n"
        
        if rules is None or len(rules) == 0:
            text += "No association rules found with current parameters.\n"
            text += "Try decreasing the minimum confidence value."
        else:
            text += f"Generated {len(rules)} association rules\n\n"
            
            # Show rule statistics
            stats = self.rule_generator.get_rule_statistics()
            text += "RULE STATISTICS:\n"
            text += f"  Confidence: {stats['min_confidence']:.3f} - {stats['max_confidence']:.3f}\n"
            text += f"  Lift: {stats['min_lift']:.3f} - {stats['max_lift']:.3f}\n"
            text += f"  Support: {rules['support'].min():.3f} - {rules['support'].max():.3f}\n\n"
            
            # Show top rules
            text += "TOP ASSOCIATION RULES:\n" + "-"*60 + "\n"
            top_rules = self.rule_generator.get_top_rules(12)
            for i, rule in enumerate(top_rules, 1):
                antecedents = ', '.join(rule['antecedents'])
                consequents = ', '.join(rule['consequents'])
                text += f"{i:2d}. {antecedents} → {consequents}\n"
                text += f"     Confidence: {rule['confidence']:.3f} | "
                text += f"Lift: {rule['lift']:.3f} | "
                text += f"Support: {rule['support']:.3f}\n\n"
        
        self.rules_results_text.delete('1.0', tk.END)
        self.rules_results_text.insert('1.0', text)
        self.rules_results_text.config(state='disabled')
    
    def display_recommendations(self, input_items, recommendations):
        """Display recommendations"""
        text = f"RECOMMENDATIONS FOR: {', '.join(input_items)}\n"
        text += "="*80 + "\n\n"
        
        if not recommendations:
            text += "No recommendations found.\n"
            text += "Try:\n• Using different input articles\n• Adjusting mining parameters\n• Generating more association rules"
        else:
            text += f"Found {len(recommendations)} recommendations\n\n"
            
            for i, rec in enumerate(recommendations, 1):
                text += f"{i}. 🎯 {rec['item']}\n"
                text += f"   Confidence: {rec['confidence']:.3f}\n"
                text += f"   Lift: {rec['lift']:.3f}\n"
                text += f"   Support: {rec['support']:.3f}\n"
                text += f"   Based on rule: {rec['rule_type']}\n\n"
        
        self.rec_text.delete('1.0', tk.END)
        self.rec_text.insert('1.0', text)
        self.rec_text.config(state='disabled')
    
    def update_results_summary(self):
        """Update results summary tab"""
        text = "MINING AND RULES SUMMARY\n"
        text += "="*70 + "\n\n"
        
        # Data statistics
        if self.transactions_loaded:
            data_stats = self.data_loader.get_transaction_stats()
            text += "📊 DATA STATISTICS:\n"
            text += f"  Transactions: {data_stats.get('total_transactions', 0)}\n"
            text += f"  Unique Items: {data_stats.get('total_unique_items', 0)}\n"
            text += f"  Avg Transaction Length: {data_stats.get('avg_transaction_length', 0):.2f}\n\n"
        
        # Mining statistics
        if self.itemsets_mined:
            mining_stats = self.fim_processor.get_itemset_statistics()
            text += "⚒️ MINING STATISTICS:\n"
            text += f"  Algorithm: {mining_stats.get('algorithm_used', 'N/A')}\n"
            text += f"  Execution Time: {mining_stats.get('execution_time', 0):.2f}s\n"
            text += f"  Total Itemsets: {mining_stats.get('total_itemsets', 0)}\n"
            text += f"  Support Range: {mining_stats.get('min_support', 0):.3f} - {mining_stats.get('max_support', 0):.3f}\n"
            
            if 'itemset_sizes' in mining_stats:
                text += "  Itemset Sizes:\n"
                for size, count in mining_stats['itemset_sizes'].items():
                    text += f"    Size {size}: {count} itemsets\n"
            text += "\n"
        
        # Rules statistics
        if self.rules_generated:
            rules_stats = self.rule_generator.get_rule_statistics()
            text += "📈 RULES STATISTICS:\n"
            text += f"  Total Rules: {rules_stats.get('total_rules', 0)}\n"
            text += f"  Execution Time: {rules_stats.get('execution_time', 0):.2f}s\n"
            text += f"  Confidence Range: {rules_stats.get('min_confidence', 0):.3f} - {rules_stats.get('max_confidence', 0):.3f}\n"
            text += f"  Lift Range: {rules_stats.get('min_lift', 0):.3f} - {rules_stats.get('max_lift', 0):.3f}\n\n"
        
        if not self.itemsets_mined and not self.rules_generated:
            text += "No mining or rule generation performed yet.\n"
            text += "Go to the mining tab to start frequent itemset mining."
        
        self.stats_summary_text.delete('1.0', tk.END)
        self.stats_summary_text.insert('1.0', text)
        self.stats_summary_text.config(state='disabled')