"""Assemble the course manuscript with only its necessary TeX assets."""
from pathlib import Path
import re
from zipfile import ZipFile, ZIP_DEFLATED

root = Path(__file__).resolve().parents[1]
out = root/'artifacts/final-paper.zip'
out.parent.mkdir(exist_ok=True)
files = ['paper/'+name for name in ('main.tex', 'main.pdf', 'controls.tex', 'references.bib', 'neurips_2025.sty')]
source = ''.join((root/f).read_text() for f in files if f.endswith('.tex'))
art = sorted(set(re.findall(r'\\fig\{[^}]+\}\{([^}]+)',source)))
files += ['figures/final/'+name+'.pdf' for name in art] + ['results/final/numbers.tex', 'LICENSE']
with ZipFile(out, 'w', compression=ZIP_DEFLATED) as z:
    for name in files:
        z.write(root/name, name)
    z.writestr('BUILD.txt', 'Tectonic 0.17.0, Liberation fonts. From the extracted root run:\ncd paper\ntectonic main.tex\n')
print(f'{out} with {len(art)} figures')
