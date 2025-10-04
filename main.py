import tkinter as tk
from gui import NewsRecommendationGUI
import warnings
import matplotlib
matplotlib.use('TkAgg')  # Set the backend to TkAgg

# Suppress warnings
warnings.filterwarnings('ignore')

def main():
    # Create main window
    root = tk.Tk()
    root.title("Advanced News Recommendation System - Frequent Itemset Mining")
    
    # Set window properties
    root.geometry("1400x900")
    root.minsize(1200, 800)
    
    # Set window icon (you can add an icon file if desired)
    try:
        root.iconbitmap('news_icon.ico')  # Optional: add an icon file
    except:
        pass  # Continue without icon if file not found
    
    # Create application
    app = NewsRecommendationGUI(root)
    
    # Center the window on screen
    root.update_idletasks()
    screen_width = root.winfo_screenwidth()
    screen_height = root.winfo_screenheight()
    window_width = root.winfo_width()
    window_height = root.winfo_height()
    
    x = (screen_width - window_width) // 2
    y = (screen_height - window_height) // 2
    root.geometry(f"+{x}+{y}")
    
    # Set style for better appearance
    set_style()
    
    # Start the application
    try:
        root.mainloop()
    except KeyboardInterrupt:
        print("\nApplication closed by user")
    except Exception as e:
        print(f"Application error: {e}")

def set_style():
    """Set ttk style for better appearance"""
    try:
        style = tk.ttk.Style()
        
        # Available themes (varies by system)
        themes = style.theme_names()
        
        # Prefer modern themes if available
        preferred_themes = ['vista', 'xpnative', 'clam', 'alt']
        for theme in preferred_themes:
            if theme in themes:
                style.theme_use(theme)
                break
        
        # Configure specific styles
        style.configure('TButton', padding=6)
        style.configure('TLabel', padding=2)
        style.configure('TEntry', padding=3)
        
    except Exception as e:
        print(f"Style configuration failed: {e}")
        # Continue with default style

if __name__ == "__main__":
    print("Starting Advanced News Recommendation System...")
    print("This may take a moment to load the dataset and initialize the application.")
    print("Please wait...\n")
    
    main()