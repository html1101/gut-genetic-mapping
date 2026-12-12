"""Run/resume the independent reference-method scan, then render Figure 2."""
import json
import os
from pathlib import Path

os.environ.setdefault('MPLBACKEND', 'Agg')
os.environ.setdefault('MPLCONFIGDIR', '/tmp/gut-matplotlib')
def main():
    root = Path(__file__).resolve().parents[1]
    os.chdir(root)
    notebook = root / 'analysis' / 'figure_2.ipynb'
    namespace = {'__name__': '__main__'}
    for cell in json.loads(notebook.read_text())['cells']:
        if cell['cell_type'] == 'code':
            exec(compile(''.join(cell['source']), str(notebook), 'exec'), namespace)


if __name__ == "__main__":
    main()
