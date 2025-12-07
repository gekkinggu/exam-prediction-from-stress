import os
import pandas as pd
import tkinter as tk
from tkinter import ttk
import threading

class MissingValuesChecker:
    def __init__(self, root):
        self.root = root
        self.root.title("Missing Values Checker - Live Grid View")
        self.root.geometry("1200x700")
        self.root.configure(bg='#2b2b2b')
        
        self.target_files = ['ACC.csv', 'BVP.csv', 'EDA.csv', 'HR.csv', 'IBI.csv', 'TEMP.csv']
        self.grid_status = [[['not_found', 0] for _ in range(30)] for _ in range(6)]
        self.grid_cells = []
        
        self.setup_ui()
        
    def setup_ui(self):
        # Title
        title_label = tk.Label(
            self.root, 
            text="MISSING VALUES CHECKER - LIVE GRID VIEW",
            font=('Consolas', 16, 'bold'),
            bg='#2b2b2b',
            fg='white'
        )
        title_label.pack(pady=10)
        
        # Legend
        legend_frame = tk.Frame(self.root, bg='#2b2b2b')
        legend_frame.pack(pady=5)
        
        legends = [
            ('Not Found', '#000000', 'white'),
            ('Checking', '#FFFF00', 'black'),
            ('No Missing', '#00FF00', 'black'),
            ('<5% Missing', '#FFFF99', 'black'),
            ('5-20% Missing', '#FFA500', 'black'),
            ('>20% Missing', '#FF0000', 'white'),
            ('Error', '#8B0000', 'white')
        ]
        
        for text, bg, fg in legends:
            legend_item = tk.Label(
                legend_frame,
                text=text,
                bg=bg,
                fg=fg,
                font=('Consolas', 9),
                padx=5,
                pady=2,
                relief=tk.RAISED
            )
            legend_item.pack(side=tk.LEFT, padx=3)
        
        # Grid frame
        grid_frame = tk.Frame(self.root, bg='#2b2b2b')
        grid_frame.pack(pady=10, padx=20)
        
        # Create grid
        for i, file_type in enumerate(self.target_files):
            row_cells = []
            
            # File name label
            file_label = tk.Label(
                grid_frame,
                text=file_type,
                font=('Consolas', 10, 'bold'),
                bg='#2b2b2b',
                fg='white',
                width=12,
                anchor='w'
            )
            file_label.grid(row=i, column=0, padx=5, pady=2)
            
            # Create 30 cells for each file
            for j in range(30):
                cell = tk.Label(
                    grid_frame,
                    text=' ',
                    font=('Consolas', 8),
                    bg='#000000',
                    fg='white',
                    width=2,
                    height=1,
                    relief=tk.RAISED,
                    borderwidth=1
                )
                cell.grid(row=i, column=j+1, padx=1, pady=2)
                row_cells.append(cell)
            
            self.grid_cells.append(row_cells)
        
        # Status label
        self.status_label = tk.Label(
            self.root,
            text="Ready to scan...",
            font=('Consolas', 10),
            bg='#2b2b2b',
            fg='white'
        )
        self.status_label.pack(pady=5)
        
        # Progress bar
        self.progress = ttk.Progressbar(
            self.root,
            orient='horizontal',
            length=800,
            mode='determinate'
        )
        self.progress.pack(pady=5)
        
        # Text area for detailed report
        text_frame = tk.Frame(self.root, bg='#2b2b2b')
        text_frame.pack(pady=10, padx=20, fill=tk.BOTH, expand=True)
        
        scrollbar = tk.Scrollbar(text_frame)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        
        self.report_text = tk.Text(
            text_frame,
            height=10,
            font=('Consolas', 9),
            bg='#1e1e1e',
            fg='white',
            yscrollcommand=scrollbar.set
        )
        self.report_text.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar.config(command=self.report_text.yview)
        
        # Start button
        self.start_button = tk.Button(
            self.root,
            text="Start Scanning",
            command=self.start_scan,
            font=('Consolas', 12, 'bold'),
            bg='#4CAF50',
            fg='white',
            padx=20,
            pady=10
        )
        self.start_button.pack(pady=10)
        
    def get_cell_color(self, status, missing_percentage):
        """Return color based on file status and missing percentage."""
        if status == 'not_found':
            return '#000000', 'white'
        elif status == 'error':
            return '#8B0000', 'white'
        elif status == 'checking':
            return '#FFFF00', 'black'
        elif missing_percentage == 0:
            return '#00FF00', 'black'
        elif missing_percentage < 5:
            return '#FFFF99', 'black'
        elif missing_percentage < 20:
            return '#FFA500', 'black'
        else:
            return '#FF0000', 'white'
    
    def update_cell(self, file_idx, occurrence_idx, status, missing_pct):
        """Update a specific cell in the grid."""
        if occurrence_idx < 30:
            self.grid_status[file_idx][occurrence_idx] = [status, missing_pct]
            bg_color, fg_color = self.get_cell_color(status, missing_pct)
            self.grid_cells[file_idx][occurrence_idx].config(bg=bg_color, fg=fg_color)
            self.root.update()
    
    def check_csv_for_missing(self, file_path):
        """Check a CSV file for missing values and return the count."""
        try:
            df = pd.read_csv(file_path)
            missing_count = df.isnull().sum().sum()
            missing_per_column = df.isnull().sum()
            total_cells = df.shape[0] * df.shape[1]
            missing_percentage = (missing_count / total_cells * 100) if total_cells > 0 else 0
            return missing_count, missing_per_column, missing_percentage
        except Exception as e:
            self.report_text.insert(tk.END, f"Error reading {file_path}: {e}\n")
            return None, None, None
    
    def scan_files(self):
        """Main scanning function."""
        self.start_button.config(state=tk.DISABLED)
        root_dir = os.getcwd()
        
        self.status_label.config(text=f"Scanning: {root_dir}")
        self.report_text.delete(1.0, tk.END)
        self.report_text.insert(tk.END, f"Searching in: {root_dir}\n")
        self.report_text.insert(tk.END, "=" * 100 + "\n\n")
        
        found_files = {name: [] for name in self.target_files}
        
        # Search through all subdirectories
        for dirpath, dirnames, filenames in os.walk(root_dir):
            for filename in filenames:
                if filename in self.target_files:
                    file_path = os.path.join(dirpath, filename)
                    found_files[filename].append(file_path)
        
        # Calculate total files for progress
        total_files = sum(len(files) for files in found_files.values())
        processed_files = 0
        
        # Check each found file
        for file_idx, file_type in enumerate(self.target_files):
            if found_files[file_type]:
                self.report_text.insert(tk.END, f"\n{file_type}:\n")
                
                for occurrence_idx, file_path in enumerate(found_files[file_type][:30]):
                    # Mark as checking
                    self.update_cell(file_idx, occurrence_idx, 'checking', 0)
                    self.status_label.config(text=f"Checking: {file_type} (occurrence {occurrence_idx + 1})")
                    
                    # Check for missing values
                    missing_count, missing_per_column, missing_pct = self.check_csv_for_missing(file_path)
                    
                    if missing_count is not None:
                        if missing_count > 0:
                            self.update_cell(file_idx, occurrence_idx, 'has_missing', missing_pct)
                            self.report_text.insert(tk.END, f"  File: {file_path}\n")
                            self.report_text.insert(tk.END, f"  [WARNING] Total missing values: {missing_count} ({missing_pct:.2f}%)\n")
                            self.report_text.insert(tk.END, "  Missing values per column:\n")
                            for col, count in missing_per_column[missing_per_column > 0].items():
                                self.report_text.insert(tk.END, f"    - {col}: {count}\n")
                        else:
                            self.update_cell(file_idx, occurrence_idx, 'no_missing', 0)
                            self.report_text.insert(tk.END, f"  File: {file_path}\n")
                            self.report_text.insert(tk.END, f"  [OK] No missing values\n")
                    else:
                        self.update_cell(file_idx, occurrence_idx, 'error', 0)
                    
                    processed_files += 1
                    self.progress['value'] = (processed_files / total_files * 100) if total_files > 0 else 100
                    self.root.update()
            else:
                self.report_text.insert(tk.END, f"\n{file_type}:\n")
                self.report_text.insert(tk.END, f"  [NOT FOUND] File not found in directory\n")
        
        self.status_label.config(text="Scan complete!")
        self.report_text.insert(tk.END, "\n" + "=" * 100 + "\n")
        self.report_text.insert(tk.END, "Scan completed successfully!\n")
        self.start_button.config(state=tk.NORMAL)
    
    def start_scan(self):
        """Start scanning in a separate thread."""
        thread = threading.Thread(target=self.scan_files)
        thread.daemon = True
        thread.start()

if __name__ == "__main__":
    root = tk.Tk()
    app = MissingValuesChecker(root)
    root.mainloop()