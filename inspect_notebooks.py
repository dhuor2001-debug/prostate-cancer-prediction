import json

with open('notebook/ccn_model.ipynb', 'r', encoding='utf-8') as f:
    nb = json.load(f)

for idx, cell in enumerate(nb.get('cells', [])):
    if cell.get('cell_type') == 'code':
        source = "".join(cell.get('source', []))
        print(f"=== Cell {idx} ===")
        print(source)
        print("-" * 50)
