"""Build the VU-SICIP prep book.

    python build.py          assemble index.html from src/*.html (sorted by name)
    python build.py --pdf    also print VU-SICIP-Admission-Prep.pdf with headless Chrome/Edge (index.html?print)

The web book and the PDF come from the same source, so they never drift apart.
"""
import glob, os, pathlib, shutil, subprocess, sys, json, re

HERE = pathlib.Path(__file__).resolve().parent
PDF = HERE / 'VU-SICIP-Admission-Prep.pdf'

def assemble():
    parts = sorted(glob.glob(str(HERE / 'src' / '*.html')))
    html = ''.join(pathlib.Path(p).read_text(encoding='utf-8') for p in parts)
    (HERE / 'index.html').write_text(html, encoding='utf-8')
    chapters = len(re.findall(r'<section class="chapter"(?![^>]*data-nonum)', html))
    widgets = len(re.findall(r'data-widget="', html))
    quizzes = 0
    for block in re.findall(r'<div class="quiz"><script type="application/json">(.*?)</script>', html, re.S):
        quizzes += len(json.loads(block))
    print(f'index.html: {chapters} chapters, {widgets} widgets, {quizzes} quiz questions')

def browser():
    for p in [r'C:\Program Files\Google\Chrome\Application\chrome.exe',
              r'C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe',
              shutil.which('chrome') or '', shutil.which('google-chrome') or '', shutil.which('chromium') or '']:
        if p and os.path.exists(p):
            return p
    sys.exit('No Chrome/Edge found for PDF printing.')

def pdf():
    url = (HERE / 'index.html').as_uri() + '?print'
    tmp = HERE / '_work' / 'chrome-profile'
    tmp.mkdir(parents=True, exist_ok=True)
    cmd = [browser(), '--headless=new', '--disable-gpu', '--no-first-run', f'--user-data-dir={tmp}',
           '--no-pdf-header-footer', '--virtual-time-budget=20000', '--run-all-compositor-stages-before-draw',
           f'--print-to-pdf={PDF}', url]
    subprocess.run(cmd, check=True, timeout=180)
    print(f'{PDF.name}: {PDF.stat().st_size // 1024} KB')

if __name__ == '__main__':
    assemble()
    if '--pdf' in sys.argv:
        pdf()
