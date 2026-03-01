import customtkinter as ctk
from tkinter import messagebox
import pandas as pd
import joblib

# Setup Classical Premium Dark Theme
ctk.set_appearance_mode("dark")  
ctk.set_default_color_theme("dark-blue")  

class ParkinsonsApp(ctk.CTk):
    def __init__(self):
        super().__init__()

        # 1. Project Name & Window Setup
        self.title("Parkinson's Disease Detection System")
        
        # --- TABDEELI YAHAN HAI: Full Screen ki bajaye Maximize ---
        self.after(0, lambda: self.state('zoomed')) # Yeh app ko maximize (max screen) kar dega
        
        self.configure(fg_color="#0f1115") # Deep premium dark background

        # Try loading the saved Model & Scaler
        try:
            self.model = joblib.load('parkinsons_model.pkl')
            self.scaler = joblib.load('scaler.pkl')
            self.model_loaded = True
        except Exception as e:
            self.model_loaded = False
            messagebox.showwarning("System Alert", "Model or Scaler not found! Please ensure .pkl files are present.")

        # --- CENTERED MAIN CONTAINER ---
        self.main_container = ctk.CTkFrame(self, fg_color="#1a1d24", corner_radius=20, border_width=1, border_color="#2c313c")
        self.main_container.place(relx=0.5, rely=0.5, anchor="center") 

        # 2. Header Section
        self.header_frame = ctk.CTkFrame(self.main_container, fg_color="transparent")
        self.header_frame.pack(pady=(30, 10), padx=50, fill="x")

        self.title_label = ctk.CTkLabel(self.header_frame, text="Parkinson's Disease Detection", 
                                        font=ctk.CTkFont(family="Helvetica", size=32, weight="bold"), text_color="#4da8da")
        self.title_label.pack()

        self.subtitle_label = ctk.CTkLabel(self.header_frame, text="Clinical Vocal Frequency Analysis System", 
                                           font=ctk.CTkFont(family="Helvetica", size=16), text_color="#8b949e")
        self.subtitle_label.pack(pady=(5,0))

        # 3. Input Section (Scrollable Dashboard)
        self.feature_names = [
            'Avg_Vocal_Freq(Hz)', 'Max_Vocal_Freq(Hz)', 'Min_Vocal_Freq(Hz)', 
            'Freq_Variation_Jitter(%)', 'Freq_Variation_Abs', 'Relative_Amplitude_Perturbation', 
            'Period_Perturbation_Quotient', 'Avg_Absolute_Diff_Jitter', 'Volume_Variation_Shimmer', 
            'Volume_Variation(dB)', 'Amplitude_Quotient_3', 'Amplitude_Quotient_5', 
            'Amplitude_Perturbation_Quotient', 'Avg_Absolute_Diff_Shimmer', 'Noise_to_Harmonics_Ratio', 
            'Harmonics_to_Noise_Ratio', 'Recurrence_Density_Entropy', 'Detrended_Fluctuation', 
            'Vocal_Freq_Spread_1', 'Vocal_Freq_Spread_2', 'Correlation_Dimension', 'Pitch_Period_Entropy'
        ]

        self.scroll_frame = ctk.CTkScrollableFrame(self.main_container, width=650, height=400, 
                                                   corner_radius=10, fg_color="#13151a")
        self.scroll_frame.pack(pady=20, padx=40)
        
        self.entries = [] 

        for feature in self.feature_names:
            entry = self.create_input_row(feature)
            self.entries.append(entry)

        # 4. Buttons Section (Predict & Exit)
        self.button_frame = ctk.CTkFrame(self.main_container, fg_color="transparent")
        self.button_frame.pack(pady=(0, 20))

        self.predict_btn = ctk.CTkButton(self.button_frame, text="Run Detection Model", 
                                         font=ctk.CTkFont(size=16, weight="bold"), 
                                         height=50, width=250, corner_radius=8,
                                         fg_color="#0066cc", hover_color="#0052a3",
                                         command=self.predict_disease)
        self.predict_btn.pack(side="left", padx=10)

        self.exit_btn = ctk.CTkButton(self.button_frame, text="Exit System", 
                                      font=ctk.CTkFont(size=16, weight="bold"), 
                                      height=50, width=150, corner_radius=8,
                                      fg_color="#cc0000", hover_color="#990000",
                                      command=self.destroy) 
        self.exit_btn.pack(side="left", padx=10)

        # 5. Result Display Panel
        self.result_frame = ctk.CTkFrame(self.main_container, corner_radius=10, fg_color="#0f1115")
        self.result_frame.pack(pady=(0, 30), padx=40, fill="x")

        self.result_label = ctk.CTkLabel(self.result_frame, text="Awaiting Patient Data...", 
                                         font=ctk.CTkFont(size=20, weight="bold"), 
                                         text_color="#8b949e", pady=20)
        self.result_label.pack()

    def create_input_row(self, label_text):
        frame = ctk.CTkFrame(self.scroll_frame, fg_color="transparent")
        frame.pack(fill="x", pady=8, padx=15)
        
        clean_label = label_text.replace("_", " ") 
        label = ctk.CTkLabel(frame, text=clean_label, width=320, anchor="w", font=ctk.CTkFont(size=14))
        label.pack(side="left", padx=10)
        
        entry = ctk.CTkEntry(frame, placeholder_text="0.00", width=160, justify="center", 
                             font=ctk.CTkFont(size=14), fg_color="#1a1d24", border_color="#303641")
        entry.pack(side="right", padx=10)
        return entry

    def predict_disease(self):
        if not self.model_loaded:
            messagebox.showerror("System Error", "AI Model is offline.")
            return

        try:
            input_values = [float(entry.get()) for entry in self.entries]
            
            # Use DataFrame with names to avoid warnings
            input_df = pd.DataFrame([input_values], columns=self.feature_names)
            std_data = self.scaler.transform(input_df)
            prediction = self.model.predict(std_data)

            if prediction[0] == 1:
                self.result_label.configure(text="⚠️ Alert: High Probability of Parkinson's Detected", 
                                            text_color="#ff4d4d") 
            else:
                self.result_label.configure(text="✅ Clear: Patient Vocal Patterns are Normal", 
                                            text_color="#00cc66") 
                
        except ValueError:
            messagebox.showerror("Validation Error", "Please fill ALL fields with numbers.")
        except Exception as e:
            messagebox.showerror("Processing Error", f"Error: {str(e)}")

if __name__ == "__main__":
    app = ParkinsonsApp()
    app.mainloop()