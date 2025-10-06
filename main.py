from gui_main import FIMNewsRecommender
import tkinter as tk
import warnings
warnings.filterwarnings('ignore')

def main():
    print("Starting News Recommendation System - Frequent Itemset Mining")
    print("=" * 60)
    
    # Create main window
    root = tk.Tk()
    root.title("FIM News Recommendation System")
    
    # Set window size and position
    root.geometry("1200x800")
    root.minsize(1000, 700)
    
    # Create application
    app = FIMNewsRecommender(root)
    
    # Center the window
    root.update_idletasks()
    screen_width = root.winfo_screenwidth()
    screen_height = root.winfo_screenheight()
    window_width = root.winfo_width()
    window_height = root.winfo_height()
    
    x = (screen_width - window_width) // 2
    y = (screen_height - window_height) // 2
    root.geometry(f"+{x}+{y}")
    
    # Start the application
    try:
        root.mainloop()
    except KeyboardInterrupt:
        print("\nApplication closed by user")
    except Exception as e:
        print(f"Application error: {e}")

if __name__ == "__main__":
    main()