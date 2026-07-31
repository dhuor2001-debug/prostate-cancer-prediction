import os
log_path = r"C:\Users\M Dhuor\.gemini\antigravity\brain\03d5ec9d-6b83-45d4-8ce9-0dafbe5ef29a\.system_generated\tasks\task-343.log"
if os.path.exists(log_path):
    with open(log_path, 'r', encoding='utf-8', errors='ignore') as f:
        lines = f.readlines()
    print("--- Log tail ---")
    for line in lines[-20:]:
        print(line.strip())
else:
    print(f"Log path does not exist: {log_path}")
