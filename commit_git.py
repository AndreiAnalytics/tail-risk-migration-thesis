import os
from git import Repo

# --- CONFIGURATION ---
repo_path = r"C:\Users\andre\Documents\Thesis-Volatility-GAS" # Path to your local git folder
clean_data_file = "AI_Trio_Final_Hourly.csv"
commit_message = "Automated upload of processed hourly data"

def upload_to_github(path, file_to_add, message):
    try:
        # 1. Access the repository
        repo = Repo(path)
        
        # 2. Check if we are on the right branch (usually 'main')
        print(f"Active branch: {repo.active_branch}")

        # 3. Add the clean data file (and the scripts)
        # Note: Your .gitignore will still protect your 40GB files!
        repo.index.add([file_to_add, "*.py", "*.ipynb"])
        
        # 4. Commit
        repo.index.commit(message)
        
        # 5. Push to GitHub
        origin = repo.remote(name='origin')
        origin.push()
        
        print("✅ Successfully pushed to GitHub!")
        
    except Exception as e:
        print(f"❌ Failed to upload: {e}")

# Run the function
upload_to_github(repo_path, clean_data_file, commit_message)