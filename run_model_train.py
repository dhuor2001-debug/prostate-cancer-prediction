import json
import sys

def run_notebook(path):
    print(f"=== Running notebook {path} ===")
    with open(path, 'r', encoding='utf-8') as f:
        nb = json.load(f)
        
    global_env = {}
    
    for idx, cell in enumerate(nb.get('cells', [])):
        if cell.get('cell_type') == 'code':
            source = "".join(cell.get('source', []))
            if not source.strip():
                continue
            print(f"Executing cell {idx}...")
            try:
                # We compile and exec in global_env
                code = compile(source, f"cell_{idx}", "exec")
                exec(code, global_env)
            except Exception as e:
                print(f"Error in cell {idx}: {type(e).__name__}: {e}")
                import traceback
                traceback.print_exc()
                return False
    print("Notebook completed successfully!")
    return True

run_notebook('notebook/model_train.ipynb')
