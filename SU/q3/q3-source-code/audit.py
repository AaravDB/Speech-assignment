import os
import pandas as pd
import matplotlib.pyplot as plt
import urllib.request

def run_audit():
    metadata_path = None
    for root, dirs, files in os.walk('/kaggle/input'):
        for file in files:
            if "SPEAKER" in file.upper():
                metadata_path = os.path.join(root, file)
                break
        if metadata_path: break

    if not metadata_path:
        metadata_path = "/kaggle/working/SPEAKERS.TXT"
        urllib.request.urlretrieve("https://www.openslr.org/resources/12/SPEAKERS.TXT", metadata_path)

    lines = []
    with open(metadata_path, 'r') as f:
        for line in f:
            if not line.startswith(';'): 
                parts = [p.strip() for p in line.split('|')]
                if len(parts) >= 5: lines.append(parts[:5])
                    
    df = pd.DataFrame(lines, columns=['ID', 'SEX', 'SUBSET', 'MINUTES', 'NAME'])
    df['MINUTES'] = pd.to_numeric(df['MINUTES'])
    train_clean = df[df['SUBSET'] == 'train-clean-100']

    gender_minutes = train_clean.groupby('SEX')['MINUTES'].sum()
    plt.figure(figsize=(8, 5))
    bars = gender_minutes.plot(kind='bar', color=['#ff9999', '#66b3ff'], edgecolor='black')
    plt.title('Documentation Debt Audit: Total Audio Duration by Gender')
    plt.ylabel('Total Minutes')
    plt.xlabel('Gender')
    plt.xticks(rotation=0)

    for bar in bars.patches:
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 100, 
                 f"{int(bar.get_height())} min", ha='center', va='bottom', fontweight='bold')

    plt.savefig("/kaggle/working/q3/audit_plots.pdf", format='pdf', bbox_inches='tight')
    print("Saved audit_plots.pdf")

if __name__ == "__main__":
    run_audit()
